package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"regexp"
	"sort"
	"strconv"
	"strings"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

func (s *server) upstream(ctx context.Context, origin, path string, values url.Values, result any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, origin+path+"?"+values.Encode(), nil)
	if err != nil {
		return err
	}
	response, err := s.http.Do(req)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode != 200 {
		return fmt.Errorf("%s returned HTTP %d", path, response.StatusCode)
	}
	if err := json.NewDecoder(io.LimitReader(response.Body, 32<<20)).Decode(result); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	return nil
}

func (s *server) promNumber(ctx context.Context, query string) (*float64, error) {
	var reply struct {
		Status string
		Error  string
		Data   struct {
			ResultType string
			Result     []struct{ Value []json.RawMessage }
		}
	}
	err := s.upstream(ctx, s.prom, "/api/v1/query", url.Values{"query": {query}}, &reply)
	if err != nil {
		return nil, err
	}
	if reply.Status != "success" || reply.Data.ResultType != "vector" {
		return nil, fmt.Errorf("invalid Prometheus vector: %s", reply.Error)
	}
	if len(reply.Data.Result) == 0 {
		return nil, nil
	}
	if len(reply.Data.Result) != 1 || len(reply.Data.Result[0].Value) != 2 {
		return nil, fmt.Errorf("expected one Prometheus sample")
	}
	var number string
	if err := json.Unmarshal(reply.Data.Result[0].Value[1], &number); err != nil {
		return nil, err
	}
	value, err := strconv.ParseFloat(number, 64)
	if err != nil {
		return nil, err
	}
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return nil, nil
	}
	return &value, nil
}

func (s *server) physicalGPUs(ctx context.Context) (*float64, error) {
	return s.promNumber(ctx, "factory:physical_gpu_count")
}

func window(r *http.Request) (string, error) {
	value := r.URL.Query().Get("window")
	switch value {
	case "":
		return "1h", nil
	case "15m", "1h", "6h", "24h":
		return value, nil
	default:
		return "", problem(400, "INVALID_WINDOW", "window must be 15m, 1h, 6h or 24h")
	}
}

type gpuNode struct {
	Name                  string `json:"name"`
	LogicalSlots          int64  `json:"logicalSlots"`
	RequestedFull         int64  `json:"requestedFull"`
	RequestedMemoryMiB    int64  `json:"requestedMemoryMiB"`
	RequestedCoresPercent int64  `json:"requestedCoresPercent"`
}

func (s *server) listGPUs(w http.ResponseWriter, r *http.Request) error {
	ctx := r.Context()
	nodes, err := s.kube.Resource(nodeGVR).List(ctx, metav1.ListOptions{})
	if err != nil {
		return err
	}
	pods, err := s.kube.Resource(podGVR).List(ctx, metav1.ListOptions{})
	if err != nil {
		return err
	}
	perNode := make(map[string]*gpuNode, len(nodes.Items))
	for _, node := range nodes.Items {
		allocatable := nestedString(node.Object, "status", "allocatable", gpuFull)
		perNode[node.GetName()] = &gpuNode{Name: node.GetName(), LogicalSlots: quantity(allocatable)}
	}
	for i := range pods.Items {
		pod := &pods.Items[i]
		totals := perNode[nestedString(pod.Object, "spec", "nodeName")]
		if totals == nil || terminalPod(pod) {
			continue
		}
		// Inference GPU requests in the supported profile are on regular containers.
		for _, entry := range nestedSlice(pod.Object, "spec", "containers") {
			values := object(object(object(entry)["resources"])["requests"])
			memory := quantity(values[gpuMemory])
			cores := quantity(values[gpuCores])
			if memory != 0 || cores != 0 {
				// HAMi can use nvidia.com/gpu alongside share quantities as a device count.
				devices := max(1, quantity(values[gpuFull]))
				totals.RequestedMemoryMiB += memory * devices
				totals.RequestedCoresPercent += cores * devices
				continue
			}
			totals.RequestedFull += quantity(values[gpuFull])
		}
	}
	items := make([]*gpuNode, 0, len(perNode))
	for _, info := range perNode {
		if info.LogicalSlots > 0 || info.RequestedFull > 0 || info.RequestedMemoryMiB > 0 {
			items = append(items, info)
		}
	}
	sort.Slice(items, func(i, j int) bool { return items[i].Name < items[j].Name })
	physical, err := s.physicalGPUs(ctx)
	if err != nil {
		return err
	}
	jsonReply(w, 200, map[string]any{"physicalCount": physical, "physicalSource": "dcgm", "items": items})
	return nil
}

func (s *server) modelMetrics(w http.ResponseWriter, r *http.Request) error {
	span, err := window(r)
	if err != nil {
		return err
	}
	model, err := s.namedModel(r)
	if err != nil {
		return err
	}
	pods, err := s.modelPods(r.Context(), model)
	if err != nil {
		return err
	}
	var rate, ttft *float64
	if len(pods) > 0 {
		names := make([]string, 0, len(pods))
		for _, pod := range pods {
			names = append(names, regexp.QuoteMeta(pod.GetName()))
		}
		match := "{namespace=" + strconv.Quote(modelNamespace) + ",pod=~" + strconv.Quote(strings.Join(names, "|")) + "}"
		tokens := "sum(rate(vllm:generation_tokens_total" + match + "[" + span + "]))"
		latency := "1000 * histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket" + match + "[" + span + "])))"
		rate, err = s.promNumber(r.Context(), tokens)
		if err != nil {
			return err
		}
		ttft, err = s.promNumber(r.Context(), latency)
		if err != nil {
			return err
		}
	}
	jsonReply(w, 200, map[string]any{"window": span, "source": "prometheus", "outputTokensPerSecond": rate, "ttftP95Ms": ttft})
	return nil
}

func (s *server) costs(w http.ResponseWriter, r *http.Request) error {
	span, err := window(r)
	if err != nil {
		return err
	}
	var reply struct {
		Code int
		Data map[string]struct{ TotalCost *float64 }
	}
	if err := s.upstream(r.Context(), s.openCost, "/assets", url.Values{"window": {span}}, &reply); err != nil {
		return err
	}
	if reply.Code != 200 {
		return fmt.Errorf("OpenCost /assets returned envelope code %d", reply.Code)
	}
	var total *float64
	for _, asset := range reply.Data {
		if asset.TotalCost == nil {
			return fmt.Errorf("OpenCost asset missing totalCost")
		}
		if total == nil {
			total = new(float64)
		}
		*total += *asset.TotalCost
	}
	physical, err := s.physicalGPUs(r.Context())
	if err != nil {
		return err
	}
	jsonReply(w, 200, map[string]any{"window": span, "currency": "USD", "source": "opencost", "clusterAssetCostUSD": total, "physicalGpuCount": physical})
	return nil
}
