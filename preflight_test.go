package main

import (
	"context"
	"errors"
	"strings"
	"testing"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
)

const qwen4Recipe = `
model:
  model_id: Qwen/Qwen4-35B-A3B
  min_vllm_version: "0.36.0"
  docker_image:
    nvidia: vllm/vllm-openai:qwen4
  default_frontend: rust
  base_args:
    - --trust-remote-code
    - --enable-prefix-caching
features:
  reasoning:
    args: ["--reasoning-parser", "qwen4"]
  text_only:
    args: ["--language-model-only"]
opt_in_features: ["text_only"]
variants:
  bf16:
    precision: bf16
    vram_minimum_gb: 88
`

func catalogInput(name, model string) createModelRequest {
	replicas := int64(1)
	return createModelRequest{
		Name: name, Replicas: &replicas, TensorParallel: 1, GPU: gpuConfig{Mode: "full"},
		Source: &modelSource{Provider: "hf", Model: model, Revision: "c93e56b88723044caa5fb44d752795e41f7a0cc8"},
	}
}

func testServer(recipe []byte, found bool, config []byte) *server {
	return &server{
		recipeFixture: func(context.Context, string) ([]byte, bool, error) {
			return recipe, found, nil
		},
		configFixture: func(context.Context, modelSource) ([]byte, error) {
			return config, nil
		},
		memoryFixture: func(context.Context, string, int64) (memoryEstimate, error) {
			return memoryEstimate{Status: "estimated", Source: "llm-d-planner", ModelMemoryGiB: 72.7, PerTokenKVBytes: 163840}, nil
		},
	}
}

func mainContainer(t *testing.T, model *unstructured.Unstructured) map[string]any {
	t.Helper()
	for _, item := range nestedSlice(model.Object, "spec", "template", "containers") {
		container := object(item)
		if container["name"] == "main" {
			return container
		}
	}
	t.Fatal("main container missing")
	return nil
}

func envValue(container map[string]any, name string) (string, bool) {
	for _, value := range nestedSlice(container, "env") {
		arg := object(value)
		if arg["name"] == name {
			return nestedString(arg, "value"), true
		}
	}
	return "", false
}

func TestQwen4PreviewUsesVLLMRecipeInsteadOfSmallModelArgs(t *testing.T) {
	server := testServer([]byte(qwen4Recipe), true, []byte(`{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe"}`))
	model, _, report, err := server.renderForCluster(context.Background(), catalogInput("qwen4", "Qwen/Qwen4-35B-A3B"))
	if err != nil {
		t.Fatal(err)
	}
	if report.ParameterSource != "vllm-recipe" || report.Runtime.Image != "docker.io/vllm/vllm-openai:qwen4" {
		t.Fatalf("runtime = %+v", report.Runtime)
	}
	if report.Runtime.Architecture != "Qwen4MoeForConditionalGeneration" || report.Runtime.Capabilities != nil {
		t.Fatalf("qwen4 image has no registry snapshot, got %+v", report.Runtime)
	}
	server.previewScheduling(context.Background(), catalogInput("qwen4", "Qwen/Qwen4-35B-A3B"), report)
	if report.Memory == nil || report.Memory.ModelMemoryGiB != 72.7 || report.Memory.Source != "llm-d-planner" {
		t.Fatalf("memory = %+v", report.Memory)
	}
	container := mainContainer(t, model)
	if container["image"] != "docker.io/vllm/vllm-openai:qwen4" {
		t.Fatalf("image = %v", container["image"])
	}
	args, ok := envValue(container, "VLLM_ADDITIONAL_ARGS")
	if !ok || !strings.Contains(args, "--trust-remote-code") || !strings.Contains(args, "--reasoning-parser qwen4") {
		t.Fatalf("args = %q", args)
	}
	if strings.Contains(args, "max-model-len") || strings.Contains(args, "enforce-eager") || strings.Contains(args, "dtype") || strings.Contains(args, "language-model-only") {
		t.Fatalf("small-model or opt-in arguments leaked into %q", args)
	}
	if got, ok := envValue(container, "VLLM_USE_RUST_FRONTEND"); !ok || got != "1" {
		t.Fatalf("rust frontend = %q present=%v", got, ok)
	}
	if model.GetAnnotations()[parameterSourceKey] != "vllm-recipe" {
		t.Fatalf("annotations = %v", model.GetAnnotations())
	}
	if !strings.Contains(nestedString(model.Object, "spec", "model", "uri"), "Qwen/Qwen4-35B-A3B:c93e56b88723044caa5fb44d752795e41f7a0cc8") {
		t.Fatal("recipe variant retargeted the requested checkpoint")
	}
}

func TestCatalogModelWithoutRecipeUsesVLLMDefaults(t *testing.T) {
	server := testServer(nil, false, []byte(`{"architectures":["Qwen2ForCausalLM"]}`))
	model, _, report, err := server.renderForCluster(context.Background(), catalogInput("qwen-small", "Qwen/Qwen2.5-0.5B-Instruct"))
	if err != nil {
		t.Fatal(err)
	}
	if report.ParameterSource != "vllm-defaults" || report.Runtime.Image != "" {
		t.Fatalf("report = %+v", report)
	}
	if report.Runtime.Capabilities == nil || !report.Runtime.Capabilities.servesChat() {
		t.Fatalf("capabilities = %+v", report.Runtime.Capabilities)
	}
	container := mainContainer(t, model)
	if _, ok := container["image"]; ok {
		t.Fatalf("default runtime should keep the controller image, got %v", container["image"])
	}
	if _, ok := envValue(container, "VLLM_ADDITIONAL_ARGS"); ok {
		t.Fatal("vLLM defaults were overridden")
	}
	if _, ok := envValue(container, "LIBRARY_PATH"); !ok {
		t.Fatal("template environment was dropped")
	}
}

func TestUnknownArchitectureIsRejectedOnDefaultRuntime(t *testing.T) {
	server := testServer(nil, false, []byte(`{"architectures":["Qwen4MoeForConditionalGeneration"]}`))
	_, _, _, err := server.renderForCluster(context.Background(), catalogInput("qwen4", "Qwen/Qwen4-35B-A3B"))
	var api *apiError
	if !errors.As(err, &api) || api.Code != "RUNTIME_INCOMPATIBLE" || api.Status != 422 {
		t.Fatalf("err = %#v", err)
	}
	if !strings.Contains(api.Message, "Qwen4MoeForConditionalGeneration") || !strings.Contains(api.Message, defaultRuntimeImage) {
		t.Fatal(api.Message)
	}
}

func TestPoolingArchitectureIsRejected(t *testing.T) {
	server := testServer(nil, false, []byte(`{"architectures":["BertModel"]}`))
	_, _, _, err := server.renderForCluster(context.Background(), catalogInput("embed", "example/bert"))
	var api *apiError
	if !errors.As(err, &api) || api.Code != "RUNTIME_INCOMPATIBLE" || !strings.Contains(api.Message, "BertModel") {
		t.Fatalf("err = %#v", err)
	}
}

func TestRegistrySnapshotMatchesRuntimeImage(t *testing.T) {
	registries, err := knownRegistries()
	if err != nil {
		t.Fatal(err)
	}
	registry := registries[defaultRuntimeImage]
	if !registry.Architectures["Qwen2ForCausalLM"].servesChat() {
		t.Fatal("Qwen2ForCausalLM missing from the default runtime registry")
	}
	if _, ok := registry.Architectures["Qwen4MoeForConditionalGeneration"]; ok {
		t.Fatal("default runtime snapshot unexpectedly contains Qwen4")
	}
	if registry.Removed["PersimmonForCausalLM"] != "0.25.0" {
		t.Fatalf("removed = %v", registry.Removed["PersimmonForCausalLM"])
	}
}
