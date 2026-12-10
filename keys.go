package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"strings"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
)

const gatewayNamespace = "agentgateway-system"
const keyLabel = "token-factory.dynamia.ai/key"
const internalKeySecret = "token-factory-inference"
const gatewayKeyPolicy = "token-factory-keys"

// The console is assumed to already have a signed-in user. Until an external
// login provides that session, the page sends this fixed token.
const sessionToken = "token-factory-session"
const sessionUser = "token-factory-user"

var reviewGVR = schema.GroupVersionResource{Group: "authentication.k8s.io", Version: "v1", Resource: "tokenreviews"}
var configMapGVR = schema.GroupVersionResource{Version: "v1", Resource: "configmaps"}
var personalKeyID = regexp.MustCompile(`^tf-[a-f0-9]{32}$`)

type keyView struct {
	ID        string      `json:"id"`
	Name      string      `json:"name"`
	Owner     string      `json:"owner"`
	Services  []string    `json:"services"`
	CreatedAt metav1.Time `json:"createdAt"`
}

func (s *server) principal(r *http.Request) (string, error) {
	header := r.Header.Get("Authorization")
	token, ok := strings.CutPrefix(header, "Bearer ")
	if !ok || strings.TrimSpace(token) == "" || token != strings.TrimSpace(token) || len(token) > 12000 {
		return "", problem(401, "USER_TOKEN_REQUIRED", "send the signed-in user token")
	}
	if token == sessionToken {
		return sessionUser, nil
	}
	if s.inferenceKey == "" {
		return "", problem(503, "KEYS_DISABLED", "personal Key management is not configured")
	}
	review := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "authentication.k8s.io/v1", "kind": "TokenReview", "spec": map[string]any{"token": token},
	}}
	result, err := s.kube.Resource(reviewGVR).Create(r.Context(), review, metav1.CreateOptions{})
	if err != nil {
		// Do not return admission details for a resource whose body contains a bearer token.
		return "", problem(502, "IDENTITY_REVIEW_FAILED", "Kubernetes token review failed")
	}
	ok, _, _ = unstructured.NestedBool(result.Object, "status", "authenticated")
	user := nestedString(result.Object, "status", "user", "username")
	if !ok || user == "" || strings.HasPrefix(user, "system:") {
		return "", problem(401, "INVALID_USER_TOKEN", "a valid personal Kubernetes user token is required")
	}
	return user, nil
}

func keyViewOf(obj *unstructured.Unstructured) (keyView, error) {
	meta := obj.GetAnnotations()
	view := keyView{ID: obj.GetName(), Owner: meta[annotation+"owner"], Name: meta[annotation+"name"], CreatedAt: obj.GetCreationTimestamp()}
	if err := json.Unmarshal([]byte(meta[annotation+"services"]), &view.Services); err != nil {
		return view, fmt.Errorf("malformed service scopes for key %s", view.ID)
	}
	return view, nil
}

func (s *server) listKeys(w http.ResponseWriter, r *http.Request) error {
	user, err := s.principal(r)
	if err != nil {
		return err
	}
	list, err := s.resource(configMapGVR, gatewayNamespace).List(r.Context(), metav1.ListOptions{LabelSelector: keyLabel + "=" + fingerprint(user)[:32]})
	if err != nil {
		return err
	}
	items := make([]keyView, 0, len(list.Items))
	for i := range list.Items {
		if list.Items[i].GetAnnotations()[annotation+"owner"] != user {
			continue
		}
		view, err := keyViewOf(&list.Items[i])
		if err != nil {
			return err
		}
		items = append(items, view)
	}
	jsonReply(w, 200, map[string]any{"items": items})
	return nil
}

func (s *server) createKey(w http.ResponseWriter, r *http.Request) error {
	user, err := s.principal(r)
	if err != nil {
		return err
	}
	// Do not issue credentials until the strict Gateway policy exists.
	policy, err := s.resource(policyGVR, gatewayNamespace).Get(r.Context(), gatewayKeyPolicy, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return problem(503, "KEY_POLICY_MISSING", "install the Token Factory gateway key policy before issuing personal keys")
	}
	if err != nil {
		return err
	}
	if nestedString(policy.Object, "spec", "traffic", "apiKeyAuthentication", "mode") != "Strict" {
		return problem(503, "KEY_POLICY_INVALID", "the Token Factory gateway key policy must require authentication")
	}
	var input struct {
		Name     string   `json:"name"`
		Services []string `json:"services"`
	}
	if err := decode(w, r, &input); err != nil {
		return err
	}
	input.Name = strings.TrimSpace(input.Name)
	if input.Name == "" || len(input.Name) > 80 || len(input.Services) < 1 || len(input.Services) > 25 {
		return problem(422, "INVALID_KEY", "provide a name and between 1 and 25 model services")
	}
	paths := make([]string, 0, len(input.Services)*3)
	seen := map[string]bool{}
	for _, name := range input.Services {
		if len(name) > 63 || !extendedModelName.MatchString(name) || seen[name] {
			return problem(422, "INVALID_SERVICE_SCOPE", "service names must be valid and unique")
		}
		seen[name] = true
		model, err := s.resource(modelGVR, modelNamespace).Get(r.Context(), name, metav1.GetOptions{})
		if err != nil {
			return err
		}
		if !usesInternalGateway(model) {
			return problem(422, "INVALID_SERVICE_SCOPE", "service must use the Token Factory gateway")
		}
		prefix := "/" + modelNamespace + "/" + name + "/v1/"
		paths = append(paths, prefix+"chat/completions", prefix+"completions", prefix+"models")
	}
	id := "tf-" + randomID()
	key := "tfk_" + randomID() + randomID()
	sum := sha256.Sum256([]byte(key))
	entry, err := json.Marshal(map[string]any{"keyHash": "sha256:" + hex.EncodeToString(sum[:]), "metadata": map[string]any{"paths": paths, "internal": false, "keyId": id, "owner": user}})
	if err != nil {
		return err
	}
	services, err := json.Marshal(input.Services)
	if err != nil {
		return err
	}
	cm := &unstructured.Unstructured{Object: map[string]any{"apiVersion": "v1", "kind": "ConfigMap", "data": map[string]any{id: string(entry)}}}
	cm.SetNamespace(gatewayNamespace)
	cm.SetName(id)
	cm.SetLabels(map[string]string{keyLabel: fingerprint(user)[:32], "token-factory.dynamia.ai/gateway-key": "true"})
	cm.SetAnnotations(map[string]string{annotation + "owner": user, annotation + "name": input.Name, annotation + "services": string(services)})
	created, err := s.resource(configMapGVR, gatewayNamespace).Create(r.Context(), cm, metav1.CreateOptions{FieldValidation: metav1.FieldValidationStrict})
	if err != nil {
		return err
	}
	view, err := keyViewOf(created)
	if err != nil {
		return err
	}
	jsonReply(w, 201, map[string]any{"key": key, "record": view, "state": "propagating"})
	return nil
}

func (s *server) revokeKey(w http.ResponseWriter, r *http.Request) error {
	user, err := s.principal(r)
	if err != nil {
		return err
	}
	id := r.PathValue("id")
	if !personalKeyID.MatchString(id) {
		return problem(404, "KEY_NOT_FOUND", "personal key not found")
	}
	maps := s.resource(configMapGVR, gatewayNamespace)
	obj, err := maps.Get(r.Context(), id, metav1.GetOptions{})
	if err != nil {
		return err
	}
	if obj.GetLabels()[keyLabel] != fingerprint(user)[:32] || obj.GetAnnotations()[annotation+"owner"] != user {
		return problem(404, "KEY_NOT_FOUND", "personal key not found")
	}
	uid, version := obj.GetUID(), obj.GetResourceVersion()
	if err := maps.Delete(r.Context(), id, metav1.DeleteOptions{Preconditions: &metav1.Preconditions{UID: &uid, ResourceVersion: &version}}); err != nil {
		return err
	}
	w.WriteHeader(204)
	return nil
}
