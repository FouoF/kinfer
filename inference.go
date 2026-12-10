package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
)

type inferenceCheck struct {
	RequestID    string    `json:"requestId"`
	Source       string    `json:"source"`
	Model        string    `json:"model"`
	UID          string    `json:"-"`
	Generation   int64     `json:"generation"`
	Time         time.Time `json:"time"`
	Success      bool      `json:"success"`
	HTTPStatus   int       `json:"httpStatus,omitempty"`
	DurationMs   int64     `json:"durationMs"`
	FirstTokenMs *int64    `json:"firstTokenMs,omitempty"`
	Error        string    `json:"error,omitempty"`
	InputTokens  *int64    `json:"inputTokens,omitempty"`
	OutputTokens *int64    `json:"outputTokens,omitempty"`
}

type observations struct {
	mu     sync.Mutex
	recent []inferenceCheck
	probes map[string]inferenceCheck
}

func (s *server) record(c inferenceCheck) {
	s.activity.mu.Lock()
	defer s.activity.mu.Unlock()
	s.activity.recent = append(s.activity.recent, c)
	if len(s.activity.recent) > 512 {
		copy(s.activity.recent, s.activity.recent[len(s.activity.recent)-512:])
		s.activity.recent = s.activity.recent[:512]
	}
	if c.Source == "probe" {
		if s.activity.probes == nil {
			s.activity.probes = map[string]inferenceCheck{}
		}
		old, exists := s.activity.probes[c.UID]
		if !exists || c.Generation > old.Generation || (c.Generation == old.Generation && !c.Time.Before(old.Time)) {
			s.activity.probes[c.UID] = c
		}
	}
}

func (s *server) lastCheck(model *unstructured.Unstructured) *inferenceCheck {
	s.activity.mu.Lock()
	defer s.activity.mu.Unlock()
	c, ok := s.activity.probes[string(model.GetUID())]
	if !ok || c.Generation != model.GetGeneration() {
		return nil
	}
	return &c
}

type completion struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
		Delta struct {
			Content string `json:"content"`
		} `json:"delta"`
	} `json:"choices"`
	Usage *struct {
		Prompt     int64 `json:"prompt_tokens"`
		Completion int64 `json:"completion_tokens"`
	} `json:"usage"`
}

func randomID() string {
	var id [16]byte
	rand.Read(id[:])
	return hex.EncodeToString(id[:])
}

func (s *server) inference(ctx context.Context, v modelView, source, text string, stream bool, writer http.ResponseWriter) (check inferenceCheck, err error) {
	check = inferenceCheck{RequestID: randomID(), Source: source, Model: v.Name, UID: v.UID, Generation: v.Generation, Time: time.Now().UTC()}
	defer func() {
		check.DurationMs = time.Since(check.Time).Milliseconds()
		check.Success = err == nil
		if err != nil {
			check.Error = err.Error()
		}
		s.record(check)
	}()
	body := map[string]any{"model": v.ServedModel, "messages": []map[string]string{{"role": "user", "content": text}}, "stream": stream, "max_tokens": 256}
	if source == "probe" {
		body["max_tokens"] = 12
	}
	if stream {
		body["stream_options"] = map[string]bool{"include_usage": true}
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return check, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, v.BaseURL+"/v1/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return check, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Request-ID", check.RequestID)
	req.Header.Set("X-Token-Factory-Source", source)
	if s.inferenceKey != "" {
		req.Header.Set("Authorization", "Bearer "+s.inferenceKey)
	}
	resp, err := s.inferenceClient.Do(req)
	if err != nil {
		return check, fmt.Errorf("gateway request failed: %w", err)
	}
	defer resp.Body.Close()
	check.HTTPStatus = resp.StatusCode
	if resp.StatusCode != http.StatusOK {
		return check, fmt.Errorf("inference gateway returned HTTP %d", resp.StatusCode)
	}
	recordUsage := func(event completion) {
		if event.Usage != nil {
			check.InputTokens = &event.Usage.Prompt
			check.OutputTokens = &event.Usage.Completion
		}
	}
	if !stream {
		data, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		if err != nil {
			return check, err
		}
		var finished completion
		if json.Unmarshal(data, &finished) != nil || len(finished.Choices) == 0 || strings.TrimSpace(finished.Choices[0].Message.Content) == "" {
			return check, fmt.Errorf("gateway did not return a text completion")
		}
		recordUsage(finished)
		if writer != nil {
			writer.Header().Set("Content-Type", "application/json")
			writer.Header().Set("X-Request-ID", check.RequestID)
			if _, err = writer.Write(data); err != nil {
				return check, err
			}
		}
		return check, nil
	}
	if !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		return check, fmt.Errorf("expected text/event-stream from gateway")
	}
	writer.Header().Set("Content-Type", "text/event-stream")
	writer.Header().Set("X-Request-ID", check.RequestID)
	writer.WriteHeader(http.StatusOK)
	scanner := bufio.NewScanner(io.LimitReader(resp.Body, 4<<20))
	scanner.Buffer(make([]byte, 8192), 1<<20)
	controller := http.NewResponseController(writer)
	for scanner.Scan() {
		line := scanner.Text()
		packet, ok := strings.CutPrefix(line, "data:")
		if ok {
			packet = strings.TrimSpace(packet)
			if packet == "[DONE]" {
				if _, err := fmt.Fprintf(writer, "%s\n\n", line); err != nil {
					return check, err
				}
				return check, controller.Flush()
			}
			var event completion
			if json.Unmarshal([]byte(packet), &event) == nil {
				recordUsage(event)
				if len(event.Choices) > 0 && event.Choices[0].Delta.Content != "" && check.FirstTokenMs == nil {
					ms := time.Since(check.Time).Milliseconds()
					check.FirstTokenMs = &ms
				}
			}
		}
		if _, err := fmt.Fprintln(writer, line); err != nil {
			return check, err
		}
		if line == "" {
			if err := controller.Flush(); err != nil {
				return check, err
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return check, err
	}
	return check, fmt.Errorf("inference stream ended before completion")
}

func (s *server) modelForCall(r *http.Request) (modelView, error) {
	obj, err := s.namedModel(r)
	if err != nil {
		return modelView{}, err
	}
	v, err := s.modelView(r.Context(), obj)
	if err != nil {
		return v, err
	}
	if v.Phase != "Ready" || v.BaseURL == "" {
		return v, problem(409, "MODEL_NOT_READY", "model has no ready endpoint")
	}
	return v, nil
}

func (s *server) verifyModel(w http.ResponseWriter, r *http.Request) error {
	if err := decode(w, r, &struct{}{}); err != nil {
		return err
	}
	v, err := s.modelForCall(r)
	if err != nil {
		return err
	}
	check, _ := s.inference(r.Context(), v, "probe", "Reply with a short greeting.", false, nil)
	jsonReply(w, 200, check)
	return nil
}

func (s *server) playground(w http.ResponseWriter, r *http.Request) error {
	var input struct {
		Text   string `json:"text"`
		Stream bool   `json:"stream"`
	}
	if err := decode(w, r, &input); err != nil {
		return err
	}
	if strings.TrimSpace(input.Text) == "" || len(input.Text) > 12000 {
		return problem(422, "INVALID_TEXT", "enter up to 12000 bytes of plain text")
	}
	v, err := s.modelForCall(r)
	if err != nil {
		return err
	}
	check, err := s.inference(r.Context(), v, "playground", input.Text, input.Stream, w)
	if err != nil && w.Header().Get("X-Request-ID") == "" {
		w.Header().Set("X-Request-ID", check.RequestID)
		return problem(502, "INFERENCE_FAILED", err.Error())
	}
	return nil
}

func probeDue(last *inferenceCheck, now time.Time) bool {
	if last == nil {
		return true
	}
	if last.Success {
		return false
	}
	return !now.Before(last.Time.Add(30 * time.Second))
}

func (s *server) backgroundProbes(ctx context.Context) {
	ticker := time.NewTicker(5 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			models, err := s.resource(modelGVR, modelNamespace).List(ctx, metav1.ListOptions{})
			if err != nil {
				log.Printf("model probes: %v", err)
				continue
			}
			known := make(map[string]bool, len(models.Items))
			for i := range models.Items {
				obj := &models.Items[i]
				known[string(obj.GetUID())] = true
				if !probeDue(s.lastCheck(obj), time.Now()) {
					continue
				}
				v, err := s.modelView(ctx, obj)
				if err != nil {
					log.Printf("model probe %s: %v", obj.GetName(), err)
					continue
				}
				if v.Phase == "Ready" {
					probe, cancel := context.WithTimeout(ctx, 10*time.Second)
					_, _ = s.inference(probe, v, "probe", "Reply with a short greeting.", false, nil)
					cancel()
				}
			}
			s.activity.mu.Lock()
			for uid := range s.activity.probes {
				if !known[uid] {
					delete(s.activity.probes, uid)
				}
			}
			s.activity.mu.Unlock()
		}
	}
}

func (s *server) requestDiagnostics(w http.ResponseWriter, r *http.Request) error {
	obj, err := s.namedModel(r)
	if err != nil {
		return err
	}
	span, err := window(r)
	if err != nil {
		return err
	}
	duration, err := time.ParseDuration(span)
	if err != nil {
		return err
	}
	id := r.URL.Query().Get("requestId")
	kind := r.URL.Query().Get("source")
	if kind != "" && kind != "probe" && kind != "playground" {
		return problem(400, "INVALID_SOURCE", "source must be probe or playground")
	}
	cutoff := time.Now().Add(-duration)
	s.activity.mu.Lock()
	items := make([]inferenceCheck, 0)
	for i := len(s.activity.recent) - 1; i >= 0; i-- {
		row := s.activity.recent[i]
		if row.UID == string(obj.GetUID()) && row.Time.After(cutoff) && (id == "" || row.RequestID == id) && (kind == "" || row.Source == kind) {
			items = append(items, row)
		}
	}
	s.activity.mu.Unlock()
	events, err := s.serviceEvents(r.Context(), obj, cutoff)
	if err != nil {
		return err
	}
	jsonReply(w, 200, map[string]any{"scope": "console", "window": span, "items": items, "events": events})
	return nil
}
