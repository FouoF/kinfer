package main

import (
	"bytes"
	"context"
	"encoding/json"
	"encoding/pem"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"k8s.io/client-go/dynamic"
	"k8s.io/client-go/rest"
)

func TestPreviewSchedulingReportsUnsupportedPlannerArchitecture(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/v1/model-info" {
			t.Errorf("unexpected upstream request %s", r.URL.Path)
		}
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"detail":"Could not fetch model from HuggingFace: 'Qwen4MoeTextConfig' object has no attribute 'intermediate_size'"}`))
	}))
	defer upstream.Close()
	s := &server{plannerURL: upstream.URL, preflight: upstream.Client(), gpuDryRun: &gpuDryRunClient{}}
	report := &preflightReport{}
	s.previewScheduling(context.Background(), catalogInput("test-model", "Qwen/Qwen4-35B-A3B"), report)
	result := report.Scheduling
	if result.Status != "unavailable" || len(result.Attempts) != 0 ||
		!strings.Contains(result.Message, "尚不支持此模型架构的 TP 计算") || !strings.Contains(result.Message, "未调用调度器") {
		t.Fatalf("scheduling = %+v", result)
	}
}

func TestPreviewSchedulingRecalculatesTPAndRetries503(t *testing.T) {
	var calculated []int64
	var scheduled []gpuDryRunRequest
	var admissionChecks int
	rpm := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			t.Errorf("unexpected method %s", r.Method)
		}
		switch r.URL.Path {
		case "/api/v1/model-info":
			_ = json.NewEncoder(w).Encode(map[string]any{"model_memory_gb": 12, "possible_tp_values": []int{4, 1, 2}})
		case "/api/v1/calculate":
			var payload struct {
				TP          int64   `json:"tp"`
				Context     int64   `json:"max_model_len"`
				Utilization float64 `json:"gpu_mem_util"`
			}
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil || payload.Context != 2048 || payload.Utilization != 0.8 {
				t.Errorf("unexpected planner payload: %+v, %v", payload, err)
			}
			calculated = append(calculated, payload.TP)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"per_gpu_model_memory_gb": 12 / float64(payload.TP),
				"activation_memory_gb":    1,
				"cuda_graph_memory_gb":    0,
				"non_torch_memory_gb":     1,
				"kv_cache_detail": map[string]any{
					"attention_type": "Grouped-query attention", "num_key_value_heads": 2,
					"per_request_kv_cache_bytes": 1 << 30, "context_len": 2048, "per_token_memory_bytes": 1 << 19,
				},
			})
		case "/dry-run":
			if r.Header.Get("Authorization") != "Bearer test-service-account" {
				t.Error("missing ServiceAccount authentication")
			}
			var payload gpuDryRunRequest
			d := json.NewDecoder(r.Body)
			d.DisallowUnknownFields() // Also reject accidental poolName in the request.
			if err := d.Decode(&payload); err != nil || payload.Namespace != "model-serving" {
				t.Errorf("unexpected dry-run payload: %+v, %v", payload, err)
			}
			scheduled = append(scheduled, payload)
			if len(scheduled) == 2 {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"schedulable": payload.GPUCount == 2, "poolName": "ignored"})
		default:
			if !strings.HasPrefix(r.URL.Path, "/apis/") || r.URL.Query().Get("dryRun") != "All" || len(scheduled) != 3 {
				t.Errorf("unexpected admission request %s", r.URL)
			}
			var resource map[string]any
			if err := json.NewDecoder(r.Body).Decode(&resource); err != nil {
				t.Errorf("decode resource: %v", err)
			}
			if resource["kind"] == "LLMInferenceService" && numberAt(resource, "spec", "parallelism", "tensor") != 2 {
				t.Errorf("preflight must validate the TP=2 manifest")
			}
			admissionChecks++
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resource)
		}
	}))
	defer rpm.Close()

	ca := filepath.Join(t.TempDir(), "ca.crt")
	token := filepath.Join(t.TempDir(), "token")
	if err := os.WriteFile(ca, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: rpm.Certificate().Raw}), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(token, []byte("test-service-account"), 0600); err != nil {
		t.Fatal(err)
	}
	client, err := newGPUDryRunClient(rpm.URL+"/dry-run", ca, token)
	if err != nil {
		t.Fatal(err)
	}
	recipe := strings.Replace(qwen4Recipe, "    - --enable-prefix-caching", "    - --max-model-len=2048\n    - --gpu-memory-utilization=0.8", 1)
	s := testServer([]byte(recipe), true, []byte(`{"architectures":["Qwen4MoeForConditionalGeneration"]}`))
	s.plannerURL, s.preflight, s.gpuDryRun = rpm.URL, rpm.Client(), client
	s.kube, err = dynamic.NewForConfig(&rest.Config{Host: rpm.URL, TLSClientConfig: rest.TLSClientConfig{CAFile: ca}})
	if err != nil {
		t.Fatal(err)
	}
	input := catalogInput("test-model", "Qwen/example")
	input.TensorParallel = 0
	payload, err := json.Marshal(input)
	if err != nil {
		t.Fatal(err)
	}
	request := httptest.NewRequest(http.MethodPost, "/api/v1/namespaces/model-serving/models/preview", bytes.NewReader(payload))
	request.Header.Set("Content-Type", "application/json")
	response := httptest.NewRecorder()
	if err := s.previewModel(response, request); err != nil {
		t.Fatal(err)
	}
	var preview struct {
		TensorParallel int64           `json:"tensorParallel"`
		Preflight      preflightReport `json:"preflight"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &preview); err != nil {
		t.Fatal(err)
	}
	if preview.TensorParallel != 2 || admissionChecks != 3 {
		t.Fatalf("preview TP=%d, admission checks=%d", preview.TensorParallel, admissionChecks)
	}
	result := preview.Preflight.Scheduling
	if result.Status != "schedulable" || result.RecommendedTP != 2 || result.ContextTokens != 2048 {
		t.Fatalf("scheduling = %+v", result)
	}
	if !reflect.DeepEqual(calculated, []int64{1, 2}) {
		t.Fatalf("planner TP order: %v", calculated)
	}
	want := []gpuDryRunRequest{
		{Namespace: "model-serving", GPUCount: 1, MemoryPerGPUMiB: 19200},
		{Namespace: "model-serving", GPUCount: 2, MemoryPerGPUMiB: 10880},
		{Namespace: "model-serving", GPUCount: 2, MemoryPerGPUMiB: 10880},
	}
	if !reflect.DeepEqual(scheduled, want) {
		t.Fatalf("scheduler requests = %+v, want %+v", scheduled, want)
	}
}

func TestPreviewSchedulingChecksOnlyExplicitTP(t *testing.T) {
	var requests []string
	planner := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests = append(requests, r.URL.Path)
		switch r.URL.Path {
		case "/api/v1/model-info":
			_, _ = w.Write([]byte(`{"model_memory_gb": 12, "possible_tp_values": [1, 2, 4]}`))
		case "/api/v1/calculate":
			var payload struct {
				TP int64 `json:"tp"`
			}
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil || payload.TP != 4 {
				t.Errorf("unexpected planner payload %+v: %v", payload, err)
			}
			_, _ = w.Write([]byte(`{"per_gpu_model_memory_gb": 3, "activation_memory_gb": 1, "cuda_graph_memory_gb": 1, "non_torch_memory_gb": 1, "kv_cache_detail": {"per_request_kv_cache_bytes": 1024, "context_len": 2048}}`))
		case "/dry-run":
			var payload gpuDryRunRequest
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil || payload.GPUCount != 4 {
				t.Errorf("unexpected scheduler payload %+v: %v", payload, err)
			}
			_, _ = w.Write([]byte(`{"schedulable": false}`))
		}
	}))
	defer planner.Close()
	s := &server{plannerURL: planner.URL, preflight: planner.Client(), gpuDryRun: &gpuDryRunClient{endpoint: planner.URL + "/dry-run", http: planner.Client()}}
	input := catalogInput("test-model", "Qwen/example")
	input.TensorParallel = 4
	report := &preflightReport{}
	s.previewScheduling(context.Background(), input, report)
	if report.Scheduling.Status != "unschedulable" || !reflect.DeepEqual(requests, []string{"/api/v1/model-info", "/api/v1/calculate", "/dry-run"}) {
		t.Fatalf("scheduling = %+v, requests = %v", report.Scheduling, requests)
	}
}

func TestGPUDryRunUnavailableIsNotUnschedulable(t *testing.T) {
	for _, tc := range []struct {
		name     string
		status   int
		body     string
		attempts int
	}{
		{"persistent 503", 503, "", 2},
		{"forbidden", 403, "", 1},
		{"missing verdict", 200, `{"poolName":"example"}`, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			requests := 0
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests++
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer upstream.Close()
			client := gpuDryRunClient{endpoint: upstream.URL, http: upstream.Client()}
			got, err := client.check(context.Background(), gpuDryRunRequest{})
			if got != nil || err == nil || requests != tc.attempts {
				t.Fatalf("verdict=%v error=%v requests=%d", got, err, requests)
			}
		})
	}
}
