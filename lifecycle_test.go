package main

import (
	"testing"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
)

func TestRenderPublicModelScopeWithTensorParallelism(t *testing.T) {
	replicas, memory, cores := int64(2), int64(8192), int64(50)
	input := createModelRequest{
		Name: "qwen-service", Replicas: &replicas, TensorParallel: 2,
		GPU:    gpuConfig{Mode: "shared", MemoryMiB: &memory, CoresPercent: &cores},
		Source: &modelSource{Provider: "modelscope", Model: "Qwen/Qwen2.5-0.5B-Instruct", Revision: "v1"},
	}
	model, _, err := render(input)
	if err != nil {
		t.Fatal(err)
	}
	enabled, present, err := unstructured.NestedBool(model.Object, "spec", "storageInitializer", "enabled")
	if err != nil || !present || enabled {
		t.Fatalf("expected custom ModelScope init to replace the built-in initializer")
	}
	inits := nestedSlice(model.Object, "spec", "template", "initContainers")
	if len(inits) != 1 || nestedString(object(inits[0]), "name") != "token-factory-download" {
		t.Fatalf("expected one ModelScope downloader, got %v", inits)
	}
	tp := nestedInt(model.Object, "spec", "parallelism", "tensor")
	if tp != 2 {
		t.Fatalf("expected KServe tensor parallelism 2, got %d", tp)
	}
	main := object(nestedSlice(model.Object, "spec", "template", "containers")[0])
	if got := nestedString(main, "resources", "requests", gpuFull); got != "2" {
		t.Fatalf("expected one GPU device per TP rank, got %q", got)
	}
	if got := nestedString(model.Object, "spec", "model", "name"); got != input.Name {
		t.Fatalf("expected stable model alias, got %q", got)
	}
	if err := setModelSource(model, modelSource{Provider: "hf", Model: "Qwen/Qwen2.5-0.5B-Instruct", Revision: "v2"}); err != nil {
		t.Fatal(err)
	}
	if remaining := nestedSlice(model.Object, "spec", "template", "initContainers"); len(remaining) != 0 {
		t.Fatalf("expected the ModelScope initializer to be removed, got %v", remaining)
	}
	if got := nestedString(model.Object, "spec", "model", "name"); got != input.Name {
		t.Fatalf("changing model artifacts changed stable alias to %q", got)
	}
}
