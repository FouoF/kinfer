package main

import (
	"context"
	"fmt"
	"net/http"
	"regexp"
	"strconv"
	"strings"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
)

type modelSource struct {
	Provider string `json:"provider"`
	Model    string `json:"model"`
	Revision string `json:"revision"`
}

var modelRepoPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$`)
var modelRevisionPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$`)

func (m modelSource) validate() error {
	if (m.Provider != "hf" && m.Provider != "modelscope") || !modelRepoPattern.MatchString(m.Model) ||
		!modelRevisionPattern.MatchString(m.Revision) || strings.Contains(m.Revision, "..") {
		return problem(422, "INVALID_MODEL_SOURCE", "use an HF or ModelScope repository in owner/model form and an explicit revision")
	}
	return nil
}

func sourceFromURI(uri string) *modelSource {
	provider, rest, ok := strings.Cut(uri, "://")
	if !ok || (provider != "hf" && provider != "modelscope") {
		return nil
	}
	model, revision, _ := strings.Cut(rest, ":")
	return &modelSource{provider, model, revision}
}

func withoutNamed(items []any, name string) []any {
	kept := make([]any, 0, len(items))
	for _, item := range items {
		if nestedString(object(item), "name") != name {
			kept = append(kept, item)
		}
	}
	return kept
}

// KServe 0.21's download image supports ModelScope, but its LLMInferenceService
// controller only selects the built-in initializer for HF and S3.
func setModelSource(model *unstructured.Unstructured, src modelSource) error {
	uri := src.Provider + "://" + src.Model + ":" + src.Revision
	if err := unstructured.SetNestedField(model.Object, uri, "spec", "model", "uri"); err != nil {
		return err
	}
	const volume = "token-factory-modelscope"
	const init = "token-factory-download"
	volumes := withoutNamed(nestedSlice(model.Object, "spec", "template", "volumes"), volume)
	inits := withoutNamed(nestedSlice(model.Object, "spec", "template", "initContainers"), init)
	containers := nestedSlice(model.Object, "spec", "template", "containers")
	if src.Provider == "modelscope" {
		mount := map[string]any{"name": volume, "mountPath": "/mnt/models"}
		volumes = append(volumes, map[string]any{"name": volume, "emptyDir": map[string]any{}})
		inits = append([]any{map[string]any{"name": init, "image": "docker.io/kserve/storage-initializer:v0.21.0",
			"args": []any{uri, "/mnt/models"}, "volumeMounts": []any{mount},
			"resources": map[string]any{"requests": map[string]any{"cpu": "100m", "memory": "1Gi"}, "limits": map[string]any{"memory": "4Gi"}},
		}}, inits...)
		if err := unstructured.SetNestedField(model.Object, false, "spec", "storageInitializer", "enabled"); err != nil {
			return err
		}
	} else {
		unstructured.RemoveNestedField(model.Object, "spec", "storageInitializer")
	}
	for _, item := range containers {
		container := object(item)
		if container["name"] != "main" {
			continue
		}
		mounts := withoutNamed(nestedSlice(container, "volumeMounts"), volume)
		if src.Provider == "modelscope" {
			mounts = append(mounts, map[string]any{"name": volume, "mountPath": "/mnt/models", "readOnly": true})
		}
		if err := unstructured.SetNestedSlice(container, mounts, "volumeMounts"); err != nil {
			return err
		}
	}
	for field, items := range map[string][]any{"volumes": volumes, "initContainers": inits, "containers": containers} {
		if err := unstructured.SetNestedSlice(model.Object, items, "spec", "template", field); err != nil {
			return err
		}
	}
	return nil
}

func validateTensor(tp int64) error {
	if tp < 0 || tp > 16 {
		return problem(422, "INVALID_TENSOR_PARALLEL", "tensorParallel must be between 1 and 16")
	}
	return nil
}

const runtimeMarker = "TOKEN_FACTORY_SPEC_REVISION"

func setRuntimeShape(model *unstructured.Unstructured, gpu gpuConfig, tp int64) error {
	if err := setGPU(model, gpu, tp); err != nil {
		return err
	}
	if err := unstructured.SetNestedField(model.Object, tp, "spec", "parallelism", "tensor"); err != nil {
		return err
	}
	shape := struct {
		URI string
		GPU gpuConfig
		TP  int64
	}{nestedString(model.Object, "spec", "model", "uri"), gpu, tp}
	containers := nestedSlice(model.Object, "spec", "template", "containers")
	for _, item := range containers {
		c := object(item)
		if c["name"] != "main" {
			continue
		}
		env := withoutNamed(nestedSlice(c, "env"), runtimeMarker)
		env = append(env, map[string]any{"name": runtimeMarker, "value": fingerprint(shape)})
		if err := unstructured.SetNestedSlice(c, env, "env"); err != nil {
			return err
		}
		return unstructured.SetNestedSlice(model.Object, containers, "spec", "template", "containers")
	}
	return fmt.Errorf("main container missing from model template")
}

func sameRuntimeRevision(model, workload *unstructured.Unstructured) bool {
	marker := func(containers []any) string {
		for _, container := range containers {
			if nestedString(object(container), "name") != "main" {
				continue
			}
			for _, value := range nestedSlice(object(container), "env") {
				if nestedString(object(value), "name") == runtimeMarker {
					return nestedString(object(value), "value")
				}
			}
		}
		return ""
	}
	want := marker(nestedSlice(model.Object, "spec", "template", "containers"))
	return want == "" || want == marker(nestedSlice(workload.Object, "spec", "template", "spec", "containers"))
}

func (s *server) modelReleased(ctx context.Context, model, workload *unstructured.Unstructured) (bool, error) {
	if workload != nil && (nestedInt(workload.Object, "spec", "replicas") != 0 ||
		nestedInt(workload.Object, "status", "replicas") != 0 ||
		nestedInt(workload.Object, "status", "observedGeneration") != workload.GetGeneration()) {
		return false, nil
	}
	pods, err := s.podCandidates(ctx, model)
	if err != nil {
		return false, err
	}
	for i := range pods {
		if !terminalPod(&pods[i]) {
			return false, nil
		}
	}
	return true, nil
}

type modelChange struct {
	Replicas       int64        `json:"replicas"`
	TensorParallel int64        `json:"tensorParallel"`
	GPU            gpuConfig    `json:"gpu"`
	Source         *modelSource `json:"source,omitempty"`
}

func (s *server) changeModel(w http.ResponseWriter, r *http.Request) error {
	var change modelChange
	if err := decode(w, r, &change); err != nil {
		return err
	}
	if err := validateReplicas(change.Replicas); err != nil {
		return err
	}
	if change.TensorParallel == 0 {
		return problem(422, "INVALID_TENSOR_PARALLEL", "tensorParallel is required")
	}
	if err := validateTensor(change.TensorParallel); err != nil {
		return err
	}
	if err := validateGPU(change.GPU); err != nil {
		return err
	}
	if change.Source != nil {
		if err := change.Source.validate(); err != nil {
			return err
		}
	}
	model, err := s.mutableModel(r)
	if err != nil {
		return err
	}
	current := sourceFromURI(nestedString(model.Object, "spec", "model", "uri"))
	if change.Source != nil && (current == nil || current.Provider != change.Source.Provider || current.Model != change.Source.Model) {
		return problem(422, "MODEL_ID_IMMUTABLE", "create another service for a different model repository")
	}
	currentReplicas := nestedInt(model.Object, "spec", "replicas")
	currentGPU := extractGPU(nestedSlice(model.Object, "spec", "template", "containers"))
	currentTP := max(1, nestedInt(model.Object, "spec", "parallelism", "tensor"))
	runtimeChange := currentGPU == nil || fingerprint(currentGPU) != fingerprint(change.GPU) || currentTP != change.TensorParallel ||
		(change.Source != nil && change.Source.Revision != current.Revision)
	if runtimeChange {
		workload, err := s.workload(r.Context(), model)
		if err != nil {
			return err
		}
		released, err := s.modelReleased(r.Context(), model, workload)
		if err != nil {
			return err
		}
		if currentReplicas != 0 || !released {
			return problem(409, "STOP_REQUIRED", "stop the service and wait for resources to be released before changing GPU, TP, or model revision")
		}
	}
	if change.Source != nil && change.Source.Revision != current.Revision {
		if err := setModelSource(model, *change.Source); err != nil {
			return err
		}
	}
	if runtimeChange {
		if err := setRuntimeShape(model, change.GPU, change.TensorParallel); err != nil {
			return err
		}
	}
	if change.Source != nil && current != nil && change.Source.Revision != current.Revision {
		report, err := s.prepareRuntime(r.Context(), createModelRequest{
			Name: model.GetName(), Source: change.Source, GPU: change.GPU, TensorParallel: change.TensorParallel, Replicas: &change.Replicas,
		})
		if err != nil {
			return err
		}
		if err := applyPreparedRuntime(model, report); err != nil {
			return err
		}
	}
	if currentReplicas != 0 {
		if err := unstructured.SetNestedField(model.Object, change.Replicas, "spec", "replicas"); err != nil {
			return err
		}
	}
	meta := model.GetAnnotations()
	meta[annotation+"resume-replicas"] = strconv.FormatInt(change.Replicas, 10)
	model.SetAnnotations(meta)
	return s.writeModelUpdate(w, r, model)
}

func (s *server) powerModel(w http.ResponseWriter, r *http.Request) error {
	var input struct {
		Action string `json:"action"`
	}
	if err := decode(w, r, &input); err != nil {
		return err
	}
	if input.Action != "stop" && input.Action != "start" {
		return problem(422, "INVALID_ACTION", "action must be start or stop")
	}
	model, err := s.mutableModel(r)
	if err != nil {
		return err
	}
	meta := model.GetAnnotations()
	current := nestedInt(model.Object, "spec", "replicas")
	var desired int64
	if input.Action == "stop" {
		if current == 0 {
			return s.replyModel(w, r.Context(), 200, model, false)
		}
		meta[annotation+"resume-replicas"] = strconv.FormatInt(current, 10)
	} else {
		if current > 0 {
			return s.replyModel(w, r.Context(), 200, model, false)
		}
		workload, err := s.workload(r.Context(), model)
		if err != nil {
			return err
		}
		released, err := s.modelReleased(r.Context(), model, workload)
		if err != nil {
			return err
		}
		if !released {
			return problem(409, "STOP_IN_PROGRESS", "wait for the old instances to release resources")
		}
		desired, err = strconv.ParseInt(meta[annotation+"resume-replicas"], 10, 64)
		if err != nil || validateReplicas(desired) != nil {
			return problem(409, "REPLICAS_NOT_CONFIGURED", "configure a positive instance count before starting")
		}
	}
	model.SetAnnotations(meta)
	if err := unstructured.SetNestedField(model.Object, desired, "spec", "replicas"); err != nil {
		return err
	}
	return s.writeModelUpdate(w, r, model)
}

func (s *server) writeModelUpdate(w http.ResponseWriter, r *http.Request, model *unstructured.Unstructured) error {
	obj, err := s.resource(modelGVR, modelNamespace).Update(r.Context(), model, metav1.UpdateOptions{FieldValidation: metav1.FieldValidationStrict})
	if apierrors.IsConflict(err) {
		return problem(412, "PRECONDITION_FAILED", "the model changed; fetch it again")
	}
	if err != nil {
		return err
	}
	return s.replyModel(w, r.Context(), 200, obj, false)
}
