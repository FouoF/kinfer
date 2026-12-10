package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"

	"k8s.io/client-go/rest"
)

type gpuDryRunClient struct {
	endpoint string
	http     *http.Client
}

type gpuDryRunRequest struct {
	Namespace       string `json:"namespace"`
	GPUCount        int64  `json:"gpuCount"`
	MemoryPerGPUMiB int64  `json:"memoryPerGPUMiB"`
}

type schedulingAttempt struct {
	TensorParallel  int64  `json:"tensorParallel"`
	EstimatedMiB    int64  `json:"estimatedMiB"`
	MemoryPerGPUMiB int64  `json:"memoryPerGPUMiB"`
	Schedulable     *bool  `json:"schedulable,omitempty"`
	Message         string `json:"message,omitempty"`
}

type schedulingPreflight struct {
	Status        string              `json:"status"`
	Attempts      []schedulingAttempt `json:"attempts"`
	RecommendedTP int64               `json:"recommendedTP,omitempty"`
	ContextTokens int64               `json:"contextTokens,omitempty"`
	Message       string              `json:"message,omitempty"`
}

func newGPUDryRunClient(address, caFile, tokenFile string) (*gpuDryRunClient, error) {
	endpoint, err := url.Parse(address)
	if err != nil || endpoint.Scheme != "https" || endpoint.Hostname() == "" || endpoint.User != nil ||
		(endpoint.Path != "/dry-run" && endpoint.Path != "/dry_run") || endpoint.RawQuery != "" || endpoint.Fragment != "" {
		return nil, fmt.Errorf("TOKEN_FACTORY_GPU_DRY_RUN_URL must be an HTTPS /dry-run or /dry_run endpoint")
	}
	if tokenFile == "" {
		return nil, fmt.Errorf("GPU dry-run requires a ServiceAccount token file")
	}
	transport, err := rest.TransportFor(&rest.Config{
		BearerTokenFile: tokenFile,
		TLSClientConfig: rest.TLSClientConfig{CAFile: caFile},
	})
	if err != nil {
		return nil, fmt.Errorf("configure GPU dry-run transport: %w", err)
	}
	return &gpuDryRunClient{endpoint: endpoint.String(), http: &http.Client{
		Transport: transport,
		Timeout:   12 * time.Second,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}}, nil
}

type gpuDryRunVerdict struct {
	Schedulable *bool  `json:"schedulable"`
	PoolName    string `json:"poolName"`
}

func (c *gpuDryRunClient) check(ctx context.Context, request gpuDryRunRequest) (*gpuDryRunVerdict, error) {
	payload, err := json.Marshal(request)
	if err != nil {
		return nil, err
	}
	result, status, err := c.do(ctx, payload)
	if err == nil && status == http.StatusServiceUnavailable {
		result, status, err = c.do(ctx, payload)
	}
	if err != nil {
		return nil, err
	}
	if status != http.StatusOK {
		return nil, fmt.Errorf("GPU 调度器返回 HTTP %d。", status)
	}
	return result, nil
}

func (c *gpuDryRunClient) do(ctx context.Context, payload []byte) (*gpuDryRunVerdict, int, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(payload))
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, 0, fmt.Errorf("无法完成 GPU 调度预检。")
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, resp.StatusCode, nil
	}
	var result gpuDryRunVerdict
	decoder := json.NewDecoder(io.LimitReader(resp.Body, 4096))
	if err := decoder.Decode(&result); err != nil || result.Schedulable == nil || decoder.Decode(new(any)) != io.EOF {
		return nil, 0, fmt.Errorf("GPU 调度器返回了无效结果。")
	}
	return &result, resp.StatusCode, nil
}

type plannerTPModel struct {
	WeightGiB  float64
	PossibleTP []int64
}

func vllmArgument(args []string, flag string) string {
	for i := len(args) - 1; i >= 0; i-- {
		if value, ok := strings.CutPrefix(args[i], flag+"="); ok {
			return value
		}
		if args[i] == flag && i+1 < len(args) {
			return args[i+1]
		}
	}
	return ""
}

func (s *server) previewScheduling(ctx context.Context, input createModelRequest, report *preflightReport) {
	result := &schedulingPreflight{Status: "not_configured", Attempts: []schedulingAttempt{}}
	report.Scheduling = result
	if s.gpuDryRun == nil {
		estimate := s.estimateMemory(ctx, input.Source.Model, max(1, input.TensorParallel))
		report.Memory = &estimate
		result.Message = "尚未配置 GPU 调度预检。"
		return
	}
	result.Status = "unavailable"
	if input.Source.Provider != "hf" {
		result.Message = "当前 llm-d-planner 只读取 Hugging Face 模型，无法预检这个 ModelScope 版本。"
		return
	}
	if s.plannerURL == "" {
		result.Message = "尚未连接 llm-d-planner，无法计算单卡显存。"
		return
	}

	// Reserve time for the outer HTTP response after Kubernetes admission and runtime checks.
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	info, err := s.plannerPost(ctx, "/api/v1/model-info", map[string]any{"model_id": input.Source.Model})
	if err != nil {
		result.Message = plannerModelInfoMessage(err) + "本次未调用调度器。"
		return
	}
	model := plannerTPModel{WeightGiB: numberAt(info, "model_memory_gb")}
	for _, raw := range nestedSlice(info, "possible_tp_values") {
		if value, ok := raw.(float64); ok && value >= 1 && value <= 16 && value == math.Trunc(value) {
			model.PossibleTP = append(model.PossibleTP, int64(value))
		}
	}
	if model.WeightGiB <= 0 || len(model.PossibleTP) == 0 {
		result.Message = "显存估算器未返回有效的模型权重或 TP 候选。本次未调用调度器。"
		return
	}
	report.Memory = &memoryEstimate{Status: "estimated", Source: "llm-d-planner", ModelMemoryGiB: model.WeightGiB}
	candidates := model.PossibleTP
	slices.Sort(candidates)
	candidates = slices.Compact(candidates)
	if tp := input.TensorParallel; tp > 0 {
		if !slices.Contains(candidates, tp) {
			result.Message = fmt.Sprintf("显存估算器未将 TP=%d 列为此模型的候选。本次未调用调度器。", tp)
			return
		}
		candidates = []int64{tp}
	}

	utilization := 0.9
	if value := vllmArgument(report.Runtime.Args, "--gpu-memory-utilization"); value != "" {
		utilization, err = strconv.ParseFloat(value, 64)
		if err != nil || math.IsNaN(utilization) || utilization <= 0 || utilization > 1 {
			result.Message = "运行时显存利用率无法用于调度预检。"
			return
		}
	}
	contextTokens, _ := strconv.ParseInt(vllmArgument(report.Runtime.Args, "--max-model-len"), 10, 64)
	for _, tp := range candidates {
		attempt := schedulingAttempt{TensorParallel: tp}
		memory, err := s.perGPUMemory(ctx, input.Source.Model, model.WeightGiB, tp, contextTokens, utilization)
		if err != nil {
			attempt.Message = err.Error()
			result.Attempts = append(result.Attempts, attempt)
			result.Message = "没有得到本次调度结论。"
			return
		}
		result.ContextTokens = memory.contextTokens
		report.Memory.PerTokenKVBytes = memory.perTokenKVBytes
		attempt.EstimatedMiB = memory.miB
		attempt.MemoryPerGPUMiB = memory.miB
		if input.GPU.MemoryMiB != nil {
			attempt.MemoryPerGPUMiB = max(attempt.EstimatedMiB, *input.GPU.MemoryMiB)
		}
		verdict, err := s.gpuDryRun.check(ctx, gpuDryRunRequest{
			Namespace: modelNamespace, GPUCount: tp, MemoryPerGPUMiB: attempt.MemoryPerGPUMiB,
		})
		if err != nil {
			attempt.Message = err.Error()
			result.Attempts = append(result.Attempts, attempt)
			result.Message = "没有得到本次调度结论。"
			return
		}
		attempt.Schedulable = verdict.Schedulable
		if !*verdict.Schedulable && verdict.PoolName == "" {
			attempt.Message = "不可调度，RPM 未返回匹配的资源池。"
		}
		result.Attempts = append(result.Attempts, attempt)
		if *attempt.Schedulable {
			result.Status = "schedulable"
			result.RecommendedTP = tp
			return
		}
	}
	result.Status = "unschedulable"
}

func plannerModelInfoMessage(err error) string {
	if errors.Is(err, context.DeadlineExceeded) {
		return "查询模型显存和 TP 超时。"
	}
	var response *plannerResponseError
	if !errors.As(err, &response) {
		return "未能从显存估算器取得模型显存和 TP。"
	}
	if response.status == http.StatusBadRequest {
		switch {
		case strings.Contains(response.detail, "has no attribute 'intermediate_size'"):
			return "显存估算器尚不支持此模型架构的 TP 计算。"
		case strings.Contains(response.detail, "Transformers does not recognize this architecture"):
			return "显存估算器无法解析此模型架构。"
		}
	}
	return fmt.Sprintf("显存估算器查询模型显存和 TP 失败（HTTP %d）。", response.status)
}

type perGPUMemoryEstimate struct {
	miB, contextTokens, perTokenKVBytes int64
}

func (s *server) perGPUMemory(ctx context.Context, model string, weightGiB float64, tp, contextTokens int64, utilization float64) (perGPUMemoryEstimate, error) {
	// The planner computes the memory breakdown only when gpu_memory is set.
	// This reference budget is used only to enable those fields. The trial
	// capacity, taken from allocatable_kv_cache_memory_gb, is never used here.
	payload := map[string]any{"model_id": model, "tp": tp, "batch_size": 1, "gpu_mem_util": utilization, "gpu_memory": math.Ceil(weightGiB)}
	if contextTokens > 0 {
		payload["max_model_len"] = contextTokens
	}
	body, err := s.plannerPost(ctx, "/api/v1/calculate", payload)
	if err != nil {
		return perGPUMemoryEstimate{}, fmt.Errorf("llm-d-planner 无法计算 TP=%d 的单卡显存。", tp)
	}
	kv := object(body["kv_cache_detail"])
	weight := numberAt(body, "per_gpu_model_memory_gb")
	kvBytes := numberAt(kv, "per_request_kv_cache_bytes")
	contextLength := int64(numberAt(kv, "context_len"))
	if weight <= 0 || kvBytes <= 0 || contextLength <= 0 {
		return perGPUMemoryEstimate{}, fmt.Errorf("llm-d-planner 返回的单卡显存或 KV cache 数据不完整。")
	}
	if attention, _ := kv["attention_type"].(string); attention == "Multi-head attention" || attention == "Grouped-query attention" || attention == "Multi-query attention" {
		heads := numberAt(kv, "num_key_value_heads")
		if heads < 1 {
			return perGPUMemoryEstimate{}, fmt.Errorf("llm-d-planner 未返回有效的 KV head 数量。")
		}
		kvBytes *= math.Ceil(heads/float64(tp)) / heads
	}
	overhead := 0.0
	for _, key := range []string{"activation_memory_gb", "cuda_graph_memory_gb", "non_torch_memory_gb"} {
		value, ok := body[key].(float64)
		if !ok || value < 0 {
			return perGPUMemoryEstimate{}, fmt.Errorf("llm-d-planner 未返回有效的 %s。", key)
		}
		overhead += value
	}
	needMiB := math.Ceil((weight + overhead + kvBytes/(1<<30)) * 1024 / utilization)
	if needMiB <= 0 || needMiB >= float64(math.MaxInt64) {
		return perGPUMemoryEstimate{}, fmt.Errorf("llm-d-planner 返回的单卡显存超出可用范围。")
	}
	return perGPUMemoryEstimate{
		miB: int64(needMiB), contextTokens: contextLength, perTokenKVBytes: int64(numberAt(kv, "per_token_memory_bytes")),
	}, nil
}
