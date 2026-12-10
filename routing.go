package main

import (
	"net/http"

	"k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
)

const chatCompletionsPath = "/v1/chat/completions"

var chatBackendGVR = schema.GroupVersionResource{
	Group: "agentgateway.dev", Version: "v1alpha1", Resource: "agentgatewaybackends",
}

func inferencePoolName(service string) string { return service + "-inference-pool" }
func chatBackendName(service string) string   { return service + "-chat" }

func modelChatBackend(model *unstructured.Unstructured) *unstructured.Unstructured {
	service := model.GetName()
	spec := map[string]any{
		"backendRef": map[string]any{"group": "inference.networking.k8s.io", "kind": "InferencePool", "name": inferencePoolName(service)},
		"model":      nestedString(model.Object, "spec", "model", "name"),
		"formats":    []any{map[string]any{"type": "Completions", "path": chatCompletionsPath}},
	}
	return &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": chatBackendGVR.GroupVersion().String(),
		"kind":       "AgentgatewayBackend",
		"metadata":   map[string]any{"name": chatBackendName(service), "namespace": model.GetNamespace()},
		"spec":       map[string]any{"ai": map[string]any{"provider": map[string]any{"custom": spec}}},
	}}
}

type routeTarget struct {
	group string
	kind  string
	name  string
	port  int64
}

func routeRule(name string, target routeTarget, matches []any, rewrite string) map[string]any {
	ref := map[string]any{"group": target.group, "kind": target.kind, "name": target.name, "weight": int64(1)}
	if target.port != 0 {
		ref["port"] = target.port
	}
	rule := map[string]any{"name": name, "matches": matches, "backendRefs": []any{ref},
		"timeouts": map[string]any{"request": "0s", "backendRequest": "0s"}}
	if rewrite != "" {
		rule["filters"] = []any{map[string]any{"type": "URLRewrite", "urlRewrite": map[string]any{
			"path": map[string]any{"type": "ReplacePrefixMatch", "replacePrefixMatch": rewrite},
		}}}
	}
	return rule
}

func routeMatch(kind, path, publisher string) map[string]any {
	match := map[string]any{"path": map[string]any{"type": kind, "value": path}}
	if publisher != "" {
		match["headers"] = []any{map[string]any{"name": "X-Gateway-Model-Name", "type": "Exact", "value": publisher}}
	}
	return match
}

// Preserve KServe's public path, publisher and header matches. Switch only the
// service-scoped Chat Completions rule, which is the Token Factory API address.
func modelHTTPRoute(model *unstructured.Unstructured) map[string]any {
	name, namespace := model.GetName(), model.GetNamespace()
	prefix := "/" + namespace + "/" + name
	publisher := "publishers/" + namespace + "/models/" + nestedString(model.Object, "spec", "model", "name")
	pool := routeTarget{"inference.networking.k8s.io", "InferencePool", inferencePoolName(name), 8000}
	backend := routeTarget{"agentgateway.dev", "AgentgatewayBackend", chatBackendName(name), 0}
	workload := routeTarget{"", "Service", name + "-kserve-workload-svc", 8000}
	endpoints := []struct{ name, path string }{
		{"completions", "/v1/completions"},
		{"chat-completions", chatCompletionsPath},
		{"responses", "/v1/responses"},
		{"messages", "/v1/messages"},
	}
	var rules, headerMatches []any
	for _, endpoint := range endpoints {
		target := pool
		if endpoint.path == chatCompletionsPath {
			target = backend
		}
		rules = append(rules, routeRule("v1-"+endpoint.name+"-path", target,
			[]any{routeMatch("PathPrefix", prefix+endpoint.path, "")}, endpoint.path))
		headerMatches = append(headerMatches, routeMatch("Exact", endpoint.path, publisher), routeMatch("Exact", endpoint.path+"/", publisher))
	}
	rules = append(rules, routeRule("v1-model-routing", pool, headerMatches, ""))
	for _, endpoint := range endpoints {
		rules = append(rules, routeRule("v1-"+endpoint.name+"-publisher-path", pool,
			[]any{routeMatch("PathPrefix", "/"+publisher+endpoint.path, "")}, endpoint.path))
	}
	rules = append(rules,
		routeRule("v1-publisher-path-catch-all", workload, []any{routeMatch("PathPrefix", "/"+publisher, "")}, "/"),
		routeRule("v1-catch-all-path", workload, []any{routeMatch("PathPrefix", prefix, "")}, "/"),
		routeRule("v1-catch-all-model-routing", workload, []any{routeMatch("PathPrefix", "/", publisher)}, ""),
	)
	return map[string]any{"rules": rules}
}

type modelResource struct {
	object                    *unstructured.Unstructured
	gvr                       schema.GroupVersionResource
	step, conflict, writeFail string
}

func (s *server) ensureModelResource(r *http.Request, model *unstructured.Unstructured, item modelResource) error {
	controller := true
	item.object.SetOwnerReferences([]metav1.OwnerReference{{
		APIVersion: model.GetAPIVersion(), Kind: model.GetKind(), Name: model.GetName(), UID: model.GetUID(), Controller: &controller,
	}})
	resource := s.resource(item.gvr, model.GetNamespace())
	_, err := resource.Create(r.Context(), item.object, metav1.CreateOptions{FieldValidation: metav1.FieldValidationStrict})
	if apierrors.IsAlreadyExists(err) {
		var existing *unstructured.Unstructured
		existing, err = resource.Get(r.Context(), item.object.GetName(), metav1.GetOptions{})
		if err == nil && (!ownedBy(existing, model) || !equality.Semantic.DeepDerivative(item.object.Object["spec"], existing.Object["spec"])) {
			return &apiError{Status: http.StatusConflict, Code: item.conflict, Message: item.object.GetKind() + " ownership or spec differs",
				Resource: modelPath(model.GetName()), Step: item.step}
		}
	}
	if err != nil {
		return &apiError{Status: http.StatusBadGateway, Code: item.writeFail, Message: err.Error(),
			Resource: modelPath(model.GetName()), Step: item.step}
	}
	return nil
}

func modelGatewayResources(model, policy *unstructured.Unstructured) []modelResource {
	return []modelResource{
		{policy, policyGVR, "createEppPolicy", "POLICY_CONFLICT", "POLICY_WRITE_FAILED"},
		{modelChatBackend(model), chatBackendGVR, "createChatBackend", "BACKEND_CONFLICT", "BACKEND_WRITE_FAILED"},
	}
}

func usesModelChatBackend(model *unstructured.Unstructured) bool {
	path := "/" + model.GetNamespace() + "/" + model.GetName() + chatCompletionsPath
	for _, value := range nestedSlice(model.Object, "spec", "router", "route", "http", "spec", "rules") {
		rule := object(value)
		if nestedString(rule, "name") != "v1-chat-completions-path" {
			continue
		}
		refs := nestedSlice(rule, "backendRefs")
		matches := nestedSlice(rule, "matches")
		return len(refs) == 1 && len(matches) == 1 &&
			nestedString(object(refs[0]), "group") == chatBackendGVR.Group &&
			nestedString(object(refs[0]), "kind") == "AgentgatewayBackend" &&
			nestedString(object(refs[0]), "name") == chatBackendName(model.GetName()) &&
			nestedString(object(matches[0]), "path", "value") == path
	}
	return false
}
