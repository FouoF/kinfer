package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/dynamic"
	"sigs.k8s.io/yaml"
)

const annotation = "token-factory.dynamia.ai/"
const deploymentSelector = "app.kubernetes.io/part-of=llminferenceservice,kserve.io/component=workload,app.kubernetes.io/name="
const gpuFull = "nvidia.com/gpu"
const gpuMemory = "nvidia.com/gpumem"
const gpuCores = "nvidia.com/gpucores"

var (
	modelGVR         = schema.GroupVersionResource{Group: "serving.kserve.io", Version: "v1alpha2", Resource: "llminferenceservices"}
	policyGVR        = schema.GroupVersionResource{Group: "agentgateway.dev", Version: "v1alpha1", Resource: "agentgatewaypolicies"}
	deployGVR        = schema.GroupVersionResource{Group: "apps", Version: "v1", Resource: "deployments"}
	replicaSetGVR    = schema.GroupVersionResource{Group: "apps", Version: "v1", Resource: "replicasets"}
	podGVR           = schema.GroupVersionResource{Version: "v1", Resource: "pods"}
	nodeGVR          = schema.GroupVersionResource{Version: "v1", Resource: "nodes"}
	modelNamePattern = regexp.MustCompile(`^[a-z0-9]([a-z0-9-]{0,38}[a-z0-9])?$`)
)

type recipeRef struct {
	Name    string `json:"name"`
	Version string `json:"version"`
}
type gpuConfig struct {
	Mode         string `json:"mode"`
	MemoryMiB    *int64 `json:"memoryMiB,omitempty"`
	CoresPercent *int64 `json:"coresPercent,omitempty"`
}
type createModelRequest struct {
	Name           string       `json:"name"`
	Recipe         recipeRef    `json:"recipe"`
	Replicas       *int64       `json:"replicas"`
	GPU            gpuConfig    `json:"gpu"`
	Source         *modelSource `json:"source,omitempty"`
	TensorParallel int64        `json:"tensorParallel,omitempty"`
}
type condition struct {
	Type    string `json:"type"`
	Status  string `json:"status"`
	Reason  string `json:"reason,omitempty"`
	Message string `json:"message,omitempty"`
}
type modelView struct {
	Namespace          string          `json:"namespace"`
	Name               string          `json:"name"`
	UID                string          `json:"uid"`
	Generation         int64           `json:"generation"`
	ObservedGeneration int64           `json:"observedGeneration,omitempty"`
	Managed            bool            `json:"managed"`
	ConfiguredReplicas int64           `json:"configuredReplicas"`
	DesiredReplicas    int64           `json:"desiredReplicas"`
	ReadyReplicas      int64           `json:"readyReplicas"`
	Phase              string          `json:"phase"`
	Conditions         []condition     `json:"conditions"`
	ServedModel        string          `json:"servedModel"`
	BaseURL            string          `json:"baseURL,omitempty"`
	Recipe             *recipeRef      `json:"recipe,omitempty"`
	GPU                *gpuConfig      `json:"gpu,omitempty"`
	TensorParallel     int64           `json:"tensorParallel"`
	Source             *modelSource    `json:"source,omitempty"`
	Verification       *inferenceCheck `json:"verification,omitempty"`
	Delivered          bool            `json:"delivered"`
	ResourcesReleased  bool            `json:"resourcesReleased"`
}

func (s *server) resource(gvr schema.GroupVersionResource, namespace string) dynamic.ResourceInterface {
	return s.kube.Resource(gvr).Namespace(namespace)
}

func template(path string) (*unstructured.Unstructured, error) {
	data, err := assets.ReadFile(path)
	if err != nil {
		return nil, err
	}
	obj := &unstructured.Unstructured{}
	data, err = yaml.YAMLToJSON(data)
	if err != nil {
		return nil, err
	}
	if err := obj.UnmarshalJSON(data); err != nil {
		return nil, err
	}
	return obj, nil
}

func fingerprint(value any) string {
	encoded, err := json.Marshal(value)
	if err != nil {
		panic(err)
	} // Only JSON request types are passed here.
	hash := sha256.Sum256(encoded)
	return hex.EncodeToString(hash[:])
}

func validateGPU(gpu gpuConfig) error {
	switch gpu.Mode {
	case "full":
		if gpu.MemoryMiB == nil && gpu.CoresPercent == nil {
			return nil
		}
	case "shared":
		if gpu.MemoryMiB != nil && *gpu.MemoryMiB >= 1024 && *gpu.MemoryMiB <= 23040 &&
			gpu.CoresPercent != nil && *gpu.CoresPercent >= 1 && *gpu.CoresPercent <= 100 {
			return nil
		}
	}
	return problem(422, "INVALID_GPU", "full mode takes no share; shared mode requires 1024–23040 MiB and 1–100% cores")
}

func validateReplicas(replicas int64) error {
	if replicas < 1 || replicas > 10 {
		return problem(422, "INVALID_REPLICAS", "replicas must be between 1 and 10")
	}
	return nil
}

func createInput(w http.ResponseWriter, r *http.Request) (createModelRequest, error) {
	var input createModelRequest
	if err := decode(w, r, &input); err != nil {
		return input, err
	}
	if !modelNamePattern.MatchString(input.Name) {
		return input, problem(422, "INVALID_NAME", "name must be a DNS label of at most 40 characters")
	}
	if input.Recipe != (recipeRef{}) {
		return input, problem(422, "RECIPE_NOT_FOUND", "built-in recipes have been removed; submit a model source")
	}
	if input.Replicas == nil {
		return input, problem(422, "INVALID_REPLICAS", "replicas is required")
	}
	if err := validateReplicas(*input.Replicas); err != nil {
		return input, err
	}
	if input.Source == nil {
		return input, problem(422, "INVALID_MODEL_SOURCE", "model source is required")
	}
	if err := input.Source.validate(); err != nil {
		return input, err
	}
	if err := validateTensor(input.TensorParallel); err != nil {
		return input, err
	}
	return input, validateGPU(input.GPU)
}

func nestedString(obj map[string]any, path ...string) string {
	value, _, _ := unstructured.NestedString(obj, path...)
	return value
}
func nestedInt(obj map[string]any, path ...string) int64 {
	value, _, _ := unstructured.NestedInt64(obj, path...)
	return value
}
func nestedSlice(obj map[string]any, path ...string) []any {
	value, _, _ := unstructured.NestedSlice(obj, path...)
	return value
}
func object(value any) map[string]any {
	obj, _ := value.(map[string]any)
	return obj
}

func setGPU(obj *unstructured.Unstructured, gpu gpuConfig, tp int64) error {
	containers := nestedSlice(obj.Object, "spec", "template", "containers")
	for _, item := range containers {
		c := object(item)
		if c["name"] != "main" {
			continue
		}
		for _, kind := range []string{"requests", "limits"} {
			values, _, err := unstructured.NestedMap(c, "resources", kind)
			if err != nil {
				return err
			}
			if values == nil {
				values = map[string]any{}
			}
			delete(values, gpuFull)
			delete(values, gpuMemory)
			delete(values, gpuCores)
			if gpu.Mode == "full" || tp > 1 {
				values[gpuFull] = strconv.FormatInt(tp, 10)
			}
			if gpu.Mode == "shared" {
				values[gpuMemory] = strconv.FormatInt(*gpu.MemoryMiB, 10)
				values[gpuCores] = strconv.FormatInt(*gpu.CoresPercent, 10)
			}
			if err := unstructured.SetNestedMap(c, values, "resources", kind); err != nil {
				return err
			}
		}
		return unstructured.SetNestedSlice(obj.Object, containers, "spec", "template", "containers")
	}
	return fmt.Errorf("main container missing from model template")
}

func extractGPU(containers []any) *gpuConfig {
	for _, item := range containers {
		c := object(item)
		if c["name"] != "main" {
			continue
		}
		values, _, _ := unstructured.NestedMap(c, "resources", "requests")
		full, memory, cores := quantity(values[gpuFull]), quantity(values[gpuMemory]), quantity(values[gpuCores])
		switch {
		case full >= 1 && memory == 0 && cores == 0:
			return &gpuConfig{Mode: "full"}
		case memory > 0 && cores > 0:
			return &gpuConfig{Mode: "shared", MemoryMiB: &memory, CoresPercent: &cores}
		}
	}
	return nil
}

func quantity(value any) int64 {
	q, err := resource.ParseQuantity(fmt.Sprint(value))
	if err != nil {
		return 0
	}
	return q.Value()
}

func render(input createModelRequest) (*unstructured.Unstructured, *unstructured.Unstructured, error) {
	model, err := template("deploy/manifests/inference-service.yaml")
	if err != nil {
		return nil, nil, err
	}
	policy, err := template("deploy/manifests/epp-tls.yaml")
	if err != nil {
		return nil, nil, err
	}
	if input.Source == nil {
		return nil, nil, fmt.Errorf("model source is required")
	}
	model.SetName(input.Name)
	model.SetAnnotations(map[string]string{annotation + "create": fingerprint(input)})
	policy.SetName(input.Name + "-epp-tls")
	service := input.Name + "-epp-service"
	for _, field := range []struct {
		obj   *unstructured.Unstructured
		value any
		path  []string
	}{
		{model, *input.Replicas, []string{"spec", "replicas"}},
		{model, service, []string{"spec", "router", "scheduler", "pool", "spec", "endpointPickerRef", "name"}},
		{model, input.Name, []string{"spec", "router", "scheduler", "pool", "spec", "selector", "matchLabels", "app.kubernetes.io/name"}},
		{policy, []any{map[string]any{"group": "", "kind": "Service", "name": service, "sectionName": "9002"}}, []string{"spec", "targetRefs"}},
	} {
		if err := unstructured.SetNestedField(field.obj.Object, field.value, field.path...); err != nil {
			return nil, nil, err
		}
	}
	if err := setModelSource(model, *input.Source); err != nil {
		return nil, nil, err
	}
	if err := unstructured.SetNestedField(model.Object, input.Name, "spec", "model", "name"); err != nil {
		return nil, nil, err
	}
	if err := unstructured.SetNestedMap(model.Object, modelHTTPRoute(model), "spec", "router", "route", "http", "spec"); err != nil {
		return nil, nil, err
	}
	return model, policy, setRuntimeShape(model, input.GPU, max(1, input.TensorParallel))
}

func (s *server) renderForCluster(ctx context.Context, input createModelRequest) (*unstructured.Unstructured, *unstructured.Unstructured, *preflightReport, error) {
	report, err := s.prepareRuntime(ctx, input)
	if err != nil {
		return nil, nil, nil, err
	}
	model, policy, err := renderWithRuntime(input, report)
	return model, policy, report, err
}

func renderWithRuntime(input createModelRequest, report *preflightReport) (*unstructured.Unstructured, *unstructured.Unstructured, error) {
	model, policy, err := render(input)
	if err != nil {
		return nil, nil, err
	}
	if err := applyPreparedRuntime(model, report); err != nil {
		return nil, nil, err
	}
	return model, policy, nil
}

func (s *server) listRecipes(w http.ResponseWriter, r *http.Request) error {
	jsonReply(w, 200, map[string]any{"namespace": modelNamespace, "keysEnabled": s.inferenceKey != "", "items": []any{}})
	return nil
}

func (s *server) previewModel(w http.ResponseWriter, r *http.Request) error {
	ctx, cancel := context.WithTimeout(r.Context(), 40*time.Second)
	defer cancel()
	input, err := createInput(w, r)
	if err != nil {
		return err
	}
	report, err := s.prepareRuntime(ctx, input)
	if err != nil {
		return err
	}
	resources := []map[string]string{}
	response := map[string]any{"replicas": *input.Replicas, "gpu": input.GPU, "preflight": report}
	automatic := input.TensorParallel == 0
	if automatic {
		s.previewScheduling(ctx, input, report)
		input.TensorParallel = report.Scheduling.RecommendedTP
		if input.TensorParallel == 0 {
			response["resources"] = resources
			jsonReply(w, 200, response)
			return nil
		}
	}
	model, policy, err := renderWithRuntime(input, report)
	if err != nil {
		return err
	}
	options := metav1.CreateOptions{DryRun: []string{metav1.DryRunAll}, FieldValidation: metav1.FieldValidationStrict}
	resourcesToValidate := append([]modelResource{{object: model, gvr: modelGVR}}, modelGatewayResources(model, policy)...)
	for _, item := range resourcesToValidate {
		if _, err := s.resource(item.gvr, modelNamespace).Create(ctx, item.object, options); err != nil {
			return err
		}
		resources = append(resources, map[string]string{"apiVersion": item.object.GetAPIVersion(), "kind": item.object.GetKind(), "namespace": item.object.GetNamespace(), "name": item.object.GetName()})
	}
	if !automatic {
		s.previewScheduling(ctx, input, report)
	}
	response["resources"] = resources
	response["tensorParallel"] = input.TensorParallel
	jsonReply(w, 200, response)
	return nil
}

func modelPath(name string) string { return "/api/v1/namespaces/" + modelNamespace + "/models/" + name }

func (s *server) createModel(w http.ResponseWriter, r *http.Request) error {
	input, err := createInput(w, r)
	if err != nil {
		return err
	}
	expected, policy, _, err := s.renderForCluster(r.Context(), input)
	if err != nil {
		return err
	}
	ctx := r.Context()
	models := s.resource(modelGVR, modelNamespace)
	obj, err := models.Get(ctx, input.Name, metav1.GetOptions{})
	status := http.StatusOK
	strict := metav1.CreateOptions{FieldValidation: metav1.FieldValidationStrict}
	dry := strict
	dry.DryRun = []string{metav1.DryRunAll}
	if apierrors.IsNotFound(err) {
		if _, err = models.Create(ctx, expected, dry); err == nil {
			for _, item := range modelGatewayResources(expected, policy) {
				if _, err = s.resource(item.gvr, modelNamespace).Create(ctx, item.object, dry); err != nil {
					return err
				}
			}
			obj, err = models.Create(ctx, expected, strict)
			status = http.StatusCreated
		}
		if apierrors.IsAlreadyExists(err) {
			conflict := err
			obj, err = models.Get(ctx, input.Name, metav1.GetOptions{})
			if apierrors.IsNotFound(err) {
				return conflict
			}
			status = http.StatusOK
		}
	}
	if err != nil {
		return err
	}
	if obj.GetAnnotations()[annotation+"create"] != fingerprint(input) || obj.GetDeletionTimestamp() != nil {
		return problem(409, "MODEL_NAME_TAKEN", "a different model or creation request already owns this name")
	}
	for _, item := range modelGatewayResources(obj, policy) {
		// An exact replay for a service created before this feature must not
		// create a Backend that its stored route does not reference.
		if item.gvr == chatBackendGVR && !usesModelChatBackend(obj) {
			continue
		}
		if err := s.ensureModelResource(r, obj, item); err != nil {
			return err
		}
	}
	return s.replyModel(w, ctx, status, obj, true)
}

func ownedBy(child, parent *unstructured.Unstructured) bool {
	for _, ref := range child.GetOwnerReferences() {
		if ref.UID == parent.GetUID() && ref.Name == parent.GetName() && ref.Kind == parent.GetKind() {
			return true
		}
	}
	return false
}

func (s *server) namedModel(r *http.Request) (*unstructured.Unstructured, error) {
	name := r.PathValue("name")
	if len(name) > 63 || !extendedModelName.MatchString(name) {
		return nil, problem(404, "MODEL_NOT_FOUND", "invalid model name")
	}
	return s.resource(modelGVR, modelNamespace).Get(r.Context(), name, metav1.GetOptions{})
}

var extendedModelName = regexp.MustCompile(`^[a-z0-9]([a-z0-9-]*[a-z0-9])?$`)

func (s *server) workload(ctx context.Context, model *unstructured.Unstructured) (*unstructured.Unstructured, error) {
	list, err := s.resource(deployGVR, modelNamespace).List(ctx, metav1.ListOptions{LabelSelector: deploymentSelector + model.GetName()})
	if err != nil {
		return nil, err
	}
	for i := range list.Items {
		item := &list.Items[i]
		if ownedBy(item, model) && item.GetLabels()["app.kubernetes.io/component"] == "llminferenceservice-workload" {
			return item, nil
		}
	}
	return nil, nil
}

func (s *server) podCandidates(ctx context.Context, model *unstructured.Unstructured) ([]unstructured.Unstructured, error) {
	list, err := s.resource(podGVR, modelNamespace).List(ctx, metav1.ListOptions{LabelSelector: deploymentSelector + model.GetName()})
	if err != nil {
		return nil, err
	}
	return list.Items, nil
}

func terminalPod(p *unstructured.Unstructured) bool {
	phase := nestedString(p.Object, "status", "phase")
	return phase == "Succeeded" || phase == "Failed"
}

func (s *server) modelView(ctx context.Context, model *unstructured.Unstructured) (modelView, error) {
	annotations := model.GetAnnotations()
	view := modelView{
		Namespace: model.GetNamespace(), Name: model.GetName(), UID: string(model.GetUID()),
		Generation: model.GetGeneration(), ObservedGeneration: nestedInt(model.Object, "status", "observedGeneration"),
		Managed: annotations[annotation+"create"] != "", DesiredReplicas: nestedInt(model.Object, "spec", "replicas"),
		Phase: "Pending", Conditions: []condition{}, ServedModel: nestedString(model.Object, "spec", "model", "name"),
		GPU: extractGPU(nestedSlice(model.Object, "spec", "template", "containers")),
	}
	view.Verification = s.lastCheck(model)
	view.Source = sourceFromURI(nestedString(model.Object, "spec", "model", "uri"))
	view.TensorParallel = max(1, nestedInt(model.Object, "spec", "parallelism", "tensor"))
	if usesInternalGateway(model) && view.ServedModel != "" {
		view.BaseURL = s.gateway + "/" + model.GetNamespace() + "/" + model.GetName()
	}
	if view.Managed && annotations[annotation+"recipe"] != "" {
		view.Recipe = &recipeRef{Name: annotations[annotation+"recipe"], Version: annotations[annotation+"version"]}
	}
	ready := false
	for _, cond := range nestedSlice(model.Object, "status", "conditions") {
		c := object(cond)
		entry := condition{Type: nestedString(c, "type"), Status: nestedString(c, "status"), Reason: nestedString(c, "reason"), Message: nestedString(c, "message")}
		view.Conditions = append(view.Conditions, entry)
		if entry.Type == "Ready" && entry.Status == "True" {
			ready = true
		}
	}
	if model.GetDeletionTimestamp() != nil {
		view.Phase = "Deleting"
		return view, nil
	}
	workload, err := s.workload(ctx, model)
	if err != nil {
		return view, err
	}
	if workload != nil {
		view.ReadyReplicas = nestedInt(workload.Object, "status", "readyReplicas")
	}
	if _, configured, _ := unstructured.NestedInt64(model.Object, "spec", "replicas"); !configured {
		if workload == nil {
			return view, nil
		}
		view.DesiredReplicas = nestedInt(workload.Object, "spec", "replicas")
	}
	view.ConfiguredReplicas = view.DesiredReplicas
	if view.DesiredReplicas == 0 {
		view.ConfiguredReplicas, _ = strconv.ParseInt(annotations[annotation+"resume-replicas"], 10, 64)
		released, err := s.modelReleased(ctx, model, workload)
		if err != nil {
			return view, err
		}
		view.ResourcesReleased = released
		view.Phase = "Stopping"
		if released {
			view.Phase = "Inactive"
		}
		return view, nil
	}
	if !ready || (view.ObservedGeneration != 0 && view.ObservedGeneration != view.Generation) || workload == nil || view.ServedModel == "" || !usesInternalGateway(model) {
		return view, nil
	}
	if nestedInt(workload.Object, "spec", "replicas") != view.DesiredReplicas ||
		nestedInt(workload.Object, "status", "observedGeneration") != workload.GetGeneration() ||
		nestedInt(workload.Object, "status", "updatedReplicas") != view.DesiredReplicas ||
		nestedInt(workload.Object, "status", "replicas") != view.DesiredReplicas ||
		nestedInt(workload.Object, "status", "availableReplicas") < view.DesiredReplicas ||
		view.ReadyReplicas < view.DesiredReplicas ||
		fingerprint(extractGPU(nestedSlice(workload.Object, "spec", "template", "spec", "containers"))) != fingerprint(view.GPU) ||
		!sameRuntimeRevision(model, workload) {
		return view, nil
	}
	if view.Managed {
		policy, err := s.resource(policyGVR, modelNamespace).Get(ctx, model.GetName()+"-epp-tls", metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			return view, nil
		}
		if err != nil {
			return view, err
		}
		if !ownedBy(policy, model) {
			return view, nil
		}
	}
	view.Phase = "Ready"
	view.Delivered = view.Verification != nil && view.Verification.Success
	return view, nil
}

func usesInternalGateway(model *unstructured.Unstructured) bool {
	refs := nestedSlice(model.Object, "spec", "router", "gateway", "refs")
	if len(refs) != 1 || nestedString(object(refs[0]), "name") != "token-factory" ||
		nestedString(object(refs[0]), "namespace") != "agentgateway-system" {
		return false
	}
	route, ok, err := unstructured.NestedMap(model.Object, "spec", "router", "route")
	if err != nil || !ok {
		return false
	}
	if len(route) == 0 {
		return true
	}
	parents := nestedSlice(route, "http", "spec", "parentRefs")
	if len(parents) != 0 && (len(parents) != 1 || nestedString(object(parents[0]), "name") != "token-factory" ||
		nestedString(object(parents[0]), "namespace") != "agentgateway-system") {
		return false
	}
	return usesModelChatBackend(model)
}

func etag(obj *unstructured.Unstructured) string {
	return strconv.Quote(string(obj.GetUID()) + ":" + obj.GetResourceVersion())
}

func (s *server) replyModel(w http.ResponseWriter, ctx context.Context, status int, obj *unstructured.Unstructured, location bool) error {
	view, err := s.modelView(ctx, obj)
	if err != nil {
		return err
	}
	if location {
		w.Header().Set("Location", modelPath(obj.GetName()))
	}
	w.Header().Set("ETag", etag(obj))
	jsonReply(w, status, view)
	return nil
}

func (s *server) getModel(w http.ResponseWriter, r *http.Request) error {
	obj, err := s.namedModel(r)
	if err != nil {
		return err
	}
	return s.replyModel(w, r.Context(), 200, obj, false)
}

func (s *server) listModels(w http.ResponseWriter, r *http.Request) error {
	items, err := s.resource(modelGVR, modelNamespace).List(r.Context(), metav1.ListOptions{})
	if err != nil {
		return err
	}
	views := make([]modelView, 0, len(items.Items))
	for i := range items.Items {
		view, err := s.modelView(r.Context(), &items.Items[i])
		if err != nil {
			return err
		}
		views = append(views, view)
	}
	sort.Slice(views, func(i, j int) bool { return views[i].Name < views[j].Name })
	jsonReply(w, 200, map[string]any{"items": views})
	return nil
}

func (s *server) mutableModel(r *http.Request) (*unstructured.Unstructured, error) {
	expected := r.Header.Get("If-Match")
	if expected == "" {
		return nil, problem(428, "PRECONDITION_REQUIRED", "If-Match from the latest model GET is required")
	}
	obj, err := s.namedModel(r)
	if err != nil {
		return nil, err
	}
	if etag(obj) != expected {
		return nil, problem(412, "PRECONDITION_FAILED", "the model changed; fetch it again")
	}
	if obj.GetAnnotations()[annotation+"create"] == "" || obj.GetDeletionTimestamp() != nil {
		return nil, problem(409, "MODEL_NOT_MUTABLE", "model is externally managed or being deleted")
	}
	return obj, nil
}

func (s *server) deleteModel(w http.ResponseWriter, r *http.Request) error {
	obj, err := s.mutableModel(r)
	if err != nil {
		return err
	}
	uid, revision := obj.GetUID(), obj.GetResourceVersion()
	cascade := metav1.DeletePropagationBackground
	err = s.resource(modelGVR, modelNamespace).Delete(r.Context(), obj.GetName(), metav1.DeleteOptions{
		Preconditions: &metav1.Preconditions{UID: &uid, ResourceVersion: &revision}, PropagationPolicy: &cascade,
	})
	if apierrors.IsConflict(err) {
		return problem(412, "PRECONDITION_FAILED", "the model changed; fetch it again")
	}
	if err != nil {
		return err
	}
	w.WriteHeader(http.StatusNoContent)
	return nil
}

func (s *server) modelPods(ctx context.Context, model *unstructured.Unstructured) ([]unstructured.Unstructured, error) {
	workload, err := s.workload(ctx, model)
	if err != nil || workload == nil {
		return nil, err
	}
	sets, err := s.resource(replicaSetGVR, modelNamespace).List(ctx, metav1.ListOptions{LabelSelector: deploymentSelector + model.GetName()})
	if err != nil {
		return nil, err
	}
	candidates, err := s.podCandidates(ctx, model)
	if err != nil {
		return nil, err
	}
	var pods []unstructured.Unstructured
	for i := range candidates {
		for j := range sets.Items {
			if ownedBy(&sets.Items[j], workload) && ownedBy(&candidates[i], &sets.Items[j]) {
				pods = append(pods, candidates[i])
				break
			}
		}
	}
	return pods, nil
}

func (s *server) listInstances(w http.ResponseWriter, r *http.Request) error {
	model, err := s.namedModel(r)
	if err != nil {
		return err
	}
	pods, err := s.modelPods(r.Context(), model)
	if err != nil {
		return err
	}
	items := make([]map[string]any, 0, len(pods))
	for _, pod := range pods {
		phase := nestedString(pod.Object, "status", "phase")
		ready := false
		reason := nestedString(pod.Object, "status", "reason")
		message := nestedString(pod.Object, "status", "message")
		for _, entry := range nestedSlice(pod.Object, "status", "conditions") {
			c := object(entry)
			switch nestedString(c, "type") {
			case "Ready":
				ready = nestedString(c, "status") == "True"
			case "PodScheduled":
				if nestedString(c, "status") == "False" {
					reason, message = nestedString(c, "reason"), nestedString(c, "message")
				}
			}
		}
		if strings.TrimSpace(reason) == "" {
			for _, entry := range nestedSlice(pod.Object, "status", "containerStatuses") {
				waiting := nestedString(object(entry), "state", "waiting", "reason")
				if waiting != "" {
					reason, message = waiting, nestedString(object(entry), "state", "waiting", "message")
					break
				}
			}
		}
		items = append(items, map[string]any{"name": pod.GetName(), "node": nestedString(pod.Object, "spec", "nodeName"), "phase": phase, "ready": ready, "reason": reason, "message": message})
	}
	jsonReply(w, 200, map[string]any{"items": items})
	return nil
}
