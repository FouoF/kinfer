package main

import (
	"testing"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
)

func TestInternalGatewayRecognizesManagedChatRoute(t *testing.T) {
	model := &unstructured.Unstructured{Object: map[string]any{
		"metadata": map[string]any{"namespace": "model-serving", "name": "example"},
		"spec": map[string]any{"model": map[string]any{"name": "example"}, "router": map[string]any{
			"gateway": map[string]any{"refs": []any{map[string]any{"name": "token-factory", "namespace": "agentgateway-system"}}},
			"route":   map[string]any{},
		}},
	}}
	if !usesInternalGateway(model) {
		t.Fatal("the default KServe route must remain compatible")
	}
	spec := modelHTTPRoute(model)
	if err := unstructured.SetNestedMap(model.Object, spec, "spec", "router", "route", "http", "spec"); err != nil {
		t.Fatal(err)
	}
	if !usesInternalGateway(model) {
		t.Fatal("delivery, benchmark and Keys must recognize the managed chat route")
	}
	parents := []any{map[string]any{"name": "other-gateway", "namespace": "external"}}
	if err := unstructured.SetNestedSlice(model.Object, parents, "spec", "router", "route", "http", "spec", "parentRefs"); err != nil {
		t.Fatal(err)
	}
	if usesInternalGateway(model) {
		t.Fatal("a route with an external parent must not be treated as internal")
	}
}

func TestChatRoutePreservesKServeRoutesAndUsesOwnedPool(t *testing.T) {
	model := &unstructured.Unstructured{Object: map[string]any{
		"metadata": map[string]any{"namespace": "model-serving", "name": "example"},
		"spec":     map[string]any{"model": map[string]any{"name": "alias"}},
	}}
	spec := modelHTTPRoute(model)
	if err := unstructured.SetNestedMap(model.Object, spec, "spec", "router", "route", "http", "spec"); err != nil {
		t.Fatal(err)
	}
	if !usesModelChatBackend(model) {
		t.Fatal("the Chat Completions backend must be ensured for this model")
	}
	rules := nestedSlice(spec, "rules")
	if len(rules) != 12 {
		t.Fatalf("got %d rules, want 12", len(rules))
	}
	var chatPaths []string
	for _, value := range rules {
		rule := object(value)
		for _, value := range nestedSlice(rule, "backendRefs") {
			ref := object(value)
			if nestedString(ref, "kind") != "AgentgatewayBackend" {
				continue
			}
			if nestedString(ref, "name") != "example-chat" {
				t.Fatalf("unexpected chat backend: %v", ref)
			}
			for _, match := range nestedSlice(rule, "matches") {
				chatPaths = append(chatPaths, nestedString(object(match), "path", "value"))
			}
		}
	}
	if len(chatPaths) != 1 || chatPaths[0] != "/model-serving/example/v1/chat/completions" {
		t.Fatalf("unexpected routes to chat backend: %v", chatPaths)
	}
	backend := modelChatBackend(model)
	custom := []string{"spec", "ai", "provider", "custom"}
	if got := nestedString(backend.Object, append(custom, "backendRef", "name")...); got != "example-inference-pool" {
		t.Fatalf("got pool %q", got)
	}
	if got := nestedString(backend.Object, append(custom, "model")...); got != "alias" {
		t.Fatalf("got model %q", got)
	}
	unstructured.RemoveNestedField(model.Object, "spec", "router", "route", "http")
	if usesModelChatBackend(model) {
		t.Fatal("a legacy replay must leave its existing default route intact")
	}
}
