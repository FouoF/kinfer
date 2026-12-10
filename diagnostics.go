package main

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
)

var eventGVR = schema.GroupVersionResource{Version: "v1", Resource: "events"}

type serviceEvent struct {
	Time    time.Time `json:"time"`
	Object  string    `json:"object"`
	Type    string    `json:"type"`
	Reason  string    `json:"reason"`
	Message string    `json:"message"`
}

func (s *server) serviceEvents(ctx context.Context, obj *unstructured.Unstructured, cutoff time.Time) ([]serviceEvent, error) {
	pods, err := s.modelPods(ctx, obj)
	if err != nil {
		return nil, err
	}
	known := map[string]bool{string(obj.GetUID()): true}
	for i := range pods {
		known[string(pods[i].GetUID())] = true
	}
	events, err := s.resource(eventGVR, modelNamespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, err
	}
	items := make([]serviceEvent, 0)
	for _, e := range events.Items {
		if !known[nestedString(e.Object, "involvedObject", "uid")] {
			continue
		}
		at := e.GetCreationTimestamp().Time
		for _, field := range []string{"eventTime", "lastTimestamp"} {
			if t, err := time.Parse(time.RFC3339Nano, nestedString(e.Object, field)); err == nil && t.After(at) {
				at = t
			}
		}
		if at.Before(cutoff) {
			continue
		}
		items = append(items, serviceEvent{at, nestedString(e.Object, "involvedObject", "name"), nestedString(e.Object, "type"),
			nestedString(e.Object, "reason"), nestedString(e.Object, "message")})
	}
	return items, nil
}

func (s *server) instanceLog(w http.ResponseWriter, r *http.Request) error {
	obj, err := s.namedModel(r)
	if err != nil {
		return err
	}
	pods, err := s.modelPods(r.Context(), obj)
	if err != nil {
		return err
	}
	name := r.PathValue("pod")
	container := r.URL.Query().Get("container")
	if container == "" {
		container = "main"
	}
	if container != "main" && container != "storage-initializer" && container != "token-factory-download" {
		return problem(422, "INVALID_CONTAINER", "choose the runtime or its model initializer")
	}
	for i := range pods {
		if pods[i].GetName() != name {
			continue
		}
		for _, list := range []string{"containers", "initContainers"} {
			for _, item := range nestedSlice(pods[i].Object, "spec", list) {
				if nestedString(object(item), "name") == container {
					return s.readContainerLog(w, r, name, container)
				}
			}
		}
		return problem(404, "CONTAINER_NOT_FOUND", "container is absent from the selected pod")
	}
	return problem(404, "POD_NOT_FOUND", "pod is not owned by this service")
}

func (s *server) readContainerLog(w http.ResponseWriter, r *http.Request, pod, container string) error {
	span, err := window(r)
	if err != nil {
		return err
	}
	duration, err := time.ParseDuration(span)
	if err != nil {
		return err
	}
	if s.core == nil {
		return errors.New("Kubernetes pod log client unavailable")
	}
	stream, err := s.core.Get().Namespace(modelNamespace).Resource("pods").Name(pod).SubResource("log").
		Param("container", container).Param("tailLines", "200").Param("limitBytes", "262144").
		Param("sinceSeconds", strconv.FormatInt(int64(duration/time.Second), 10)).Stream(r.Context())
	if err != nil {
		return err
	}
	defer stream.Close()
	data, err := io.ReadAll(io.LimitReader(stream, 262144))
	if err != nil {
		return err
	}
	logText := string(data)
	if s.inferenceKey != "" {
		logText = strings.ReplaceAll(logText, s.inferenceKey, "[redacted]")
	}
	jsonReply(w, 200, map[string]any{"pod": pod, "container": container, "text": logText})
	return nil
}
