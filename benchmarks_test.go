package main

import (
	"errors"
	"strings"
	"testing"
)

func TestBenchmarkTokenizerUsesRecordedRepository(t *testing.T) {
	model := modelView{
		Name: "qwen25-05b", ServedModel: "qwen25-05b",
		BaseURL: "http://token-factory.agentgateway-system.svc.cluster.local/model-serving/qwen25-05b",
		Source:  &modelSource{Provider: "hf", Model: "Qwen/Qwen2.5-0.5B-Instruct", Revision: "7ae557604adf67be50417f59c2c2f167def9a775"},
	}
	args := benchmarkArgs(t, model)
	backend := argValue(t, args, "--backend")
	if !strings.Contains(backend, "model=qwen25-05b") || strings.Contains(backend, "Qwen/Qwen2.5-0.5B-Instruct") {
		t.Fatalf("gateway model alias changed: %s", backend)
	}
	tokenizer := argValue(t, args, "--tokenizer")
	want := "kind=huggingface_auto,model=Qwen/Qwen2.5-0.5B-Instruct,load_kwargs.revision=7ae557604adf67be50417f59c2c2f167def9a775"
	if tokenizer != want {
		t.Fatalf("tokenizer = %s", tokenizer)
	}
}

func TestBenchmarkModelScopeTokenizerOmitsForeignRevision(t *testing.T) {
	model := modelView{
		Name: "qwen25-05b", ServedModel: "qwen25-05b", BaseURL: "http://gateway/qwen25-05b",
		Source: &modelSource{Provider: "modelscope", Model: "Qwen/Qwen2.5-0.5B-Instruct", Revision: "master"},
	}
	tokenizer := argValue(t, benchmarkArgs(t, model), "--tokenizer")
	if tokenizer != "kind=huggingface_auto,model=Qwen/Qwen2.5-0.5B-Instruct" {
		t.Fatalf("tokenizer = %s", tokenizer)
	}
}

func TestBenchmarkWithoutSourceIsRejected(t *testing.T) {
	_, err := guideLLMRunArgs("bench-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", modelView{ServedModel: "qwen25-05b", BaseURL: "http://gateway"}, benchInput{2, 30, 64, 32})
	var api *apiError
	if !errors.As(err, &api) || api.Code != "TOKENIZER_UNAVAILABLE" || api.Status != 422 {
		t.Fatalf("expected tokenizer rejection, got %v", err)
	}
}

func benchmarkArgs(t *testing.T, model modelView) []any {
	t.Helper()
	job, err := newBenchmarkJob("bench-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", model, benchInput{2, 30, 64, 32}, "digest", 0, false)
	if err != nil {
		t.Fatal(err)
	}
	containers := nestedSlice(job.Object, "spec", "template", "spec", "containers")
	args, ok := object(containers[0])["args"].([]any)
	if !ok {
		t.Fatalf("args = %#v", object(containers[0])["args"])
	}
	return args
}

func argValue(t *testing.T, args []any, flag string) string {
	t.Helper()
	for i, arg := range args {
		if arg == flag && i+1 < len(args) {
			value, ok := args[i+1].(string)
			if !ok {
				t.Fatalf("%s value = %#v", flag, args[i+1])
			}
			return value
		}
	}
	t.Fatalf("missing %s in %v", flag, args)
	return ""
}
