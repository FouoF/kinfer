package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"sigs.k8s.io/yaml"
)

const benchmarkNamespace = "benchmark"
const benchmarkLabel = "app.kubernetes.io/managed-by=token-factory"

var (
	jobGVR             = schema.GroupVersionResource{Group: "batch", Version: "v1", Resource: "jobs"}
	benchIDPattern     = regexp.MustCompile(`^bench-[a-f0-9]{32}$`)
	keyPattern         = regexp.MustCompile(`^[a-zA-Z0-9._-]{1,128}$`)
	servedModelPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._/-]*$`)
)

type benchInput struct {
	Concurrency     int `json:"concurrency"`
	DurationSeconds int `json:"durationSeconds"`
	PromptTokens    int `json:"promptTokens"`
	OutputTokens    int `json:"outputTokens"`
}
type benchmarkSnapshot struct {
	Source         *modelSource `json:"source,omitempty"`
	TensorParallel int64        `json:"tensorParallel"`
	Replicas       int64        `json:"replicas"`
	GPU            *gpuConfig   `json:"gpu,omitempty"`
}

type benchmarkView struct {
	ID              string             `json:"id"`
	Namespace       string             `json:"namespace"`
	ModelName       string             `json:"modelName"`
	ModelUID        string             `json:"modelUID"`
	ModelGeneration int64              `json:"modelGeneration"`
	Recipe          *recipeRef         `json:"recipe,omitempty"`
	Parameters      benchInput         `json:"parameters"`
	Configuration   *benchmarkSnapshot `json:"configuration,omitempty"`
	Phase           string             `json:"phase"`
	CreatedAt       time.Time          `json:"createdAt"`
	Reason          string             `json:"reason,omitempty"`
	Message         string             `json:"message,omitempty"`
}

func benchPath(id string) string { return "/api/v1/namespaces/" + modelNamespace + "/benchmarks/" + id }

func newBenchmarkJob(id string, model modelView, input benchInput, digest string, price float64, authenticated bool) (*unstructured.Unstructured, error) {
	data, err := assets.ReadFile("benchmarks/guidellm.yaml")
	if err != nil {
		return nil, err
	}
	_, first, ok := strings.Cut(string(data), "\n---\n")
	if !ok {
		return nil, fmt.Errorf("missing sections in GuideLLM manifest")
	}
	_, source, ok := strings.Cut(first, "\n---\n")
	if !ok {
		return nil, fmt.Errorf("missing Job in GuideLLM manifest")
	}
	job := &unstructured.Unstructured{}
	data, err = yaml.YAMLToJSON([]byte(source))
	if err != nil {
		return nil, err
	}
	if err := job.UnmarshalJSON(data); err != nil {
		return nil, err
	}
	if job.GetKind() != "Job" {
		return nil, fmt.Errorf("GuideLLM manifest did not contain the Job template")
	}
	job.SetName(id)
	job.SetLabels(map[string]string{"app.kubernetes.io/managed-by": "token-factory"})
	parameters, err := json.Marshal(input)
	if err != nil {
		return nil, err
	}
	configuration, err := json.Marshal(benchmarkSnapshot{model.Source, model.TensorParallel, model.DesiredReplicas, model.GPU})
	if err != nil {
		return nil, err
	}
	a := map[string]string{
		annotation + "configuration": string(configuration),
		annotation + "request":       digest, annotation + "model": model.Name, annotation + "uid": model.UID,
		annotation + "generation": strconv.FormatInt(model.Generation, 10),
		annotation + "parameters": string(parameters), annotation + "node-hourly-price": strconv.FormatFloat(price, 'f', -1, 64),
	}
	if model.Recipe != nil {
		a[annotation+"recipe"], a[annotation+"version"] = model.Recipe.Name, model.Recipe.Version
	}
	job.SetAnnotations(a)
	containers := nestedSlice(job.Object, "spec", "template", "spec", "containers")
	if len(containers) != 1 {
		return nil, fmt.Errorf("expected one GuideLLM container")
	}
	container := object(containers[0])
	args, err := guideLLMRunArgs(id, model, input)
	if err != nil {
		return nil, err
	}
	container["args"] = args
	if authenticated {
		args := container["args"].([]any)
		args[2] = args[2].(string) + ",api_key=$(GATEWAY_INTERNAL_KEY)"
		container["env"] = []any{map[string]any{"name": "GATEWAY_INTERNAL_KEY", "valueFrom": map[string]any{
			"secretKeyRef": map[string]any{"name": internalKeySecret, "key": "key"},
		}}}
	}

	return job, unstructured.SetNestedSlice(job.Object, containers, "spec", "template", "spec", "containers")
}

// GuideLLM counts synthetic prompt tokens locally. The gateway model field stays the
// stable service alias; the tokenizer has to be the repository that was deployed.
func guideLLMRunArgs(id string, model modelView, input benchInput) ([]any, error) {
	if model.Source == nil {
		return nil, problem(422, "TOKENIZER_UNAVAILABLE", "the service has no recorded model repository for the benchmark tokenizer")
	}
	if err := model.Source.validate(); err != nil {
		return nil, err
	}
	tokenizer := "kind=huggingface_auto,model=" + model.Source.Model
	if model.Source.Provider == "hf" {
		tokenizer += ",load_kwargs.revision=" + model.Source.Revision
	}
	return []any{"run", "--backend", "kind=openai_http,target=" + model.BaseURL + ",model=" + model.ServedModel,
		"--profile", fmt.Sprintf("kind=concurrent,streams=%d", input.Concurrency),
		"--constraint", fmt.Sprintf("kind=max_duration,seconds=%d", input.DurationSeconds),
		"--data", fmt.Sprintf("kind=synthetic_text,prompt_tokens=%d,output_tokens=%d", input.PromptTokens, input.OutputTokens),
		"--tokenizer", tokenizer,
		"--output", "kind=json,path=/results/" + id + ".json"}, nil
}

func (s *server) createBenchmark(w http.ResponseWriter, r *http.Request) error {
	var input benchInput
	if err := decode(w, r, &input); err != nil {
		return err
	}
	if input.Concurrency < 1 || input.Concurrency > 32 || input.DurationSeconds < 5 || input.DurationSeconds > 300 ||
		input.PromptTokens < 1 || input.PromptTokens > 1024 || input.OutputTokens < 1 || input.OutputTokens > 512 {
		return problem(422, "INVALID_BENCHMARK", "supported ranges: concurrency 1–32, duration 5–300 seconds, prompt 1–1024 tokens, output 1–512 tokens")
	}
	key := r.Header.Get("Idempotency-Key")
	if !keyPattern.MatchString(key) {
		return problem(400, "INVALID_IDEMPOTENCY_KEY", "Idempotency-Key must contain 1–128 letters, digits, dots, underscores or hyphens")
	}
	id := "bench-" + fingerprint(modelNamespace + ":" + key)[:32]
	digest := fingerprint(struct {
		Model string
		Input benchInput
	}{r.PathValue("name"), input})
	jobs := s.resource(jobGVR, benchmarkNamespace)
	ctx := r.Context()
	job, err := jobs.Get(ctx, id, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		obj, err := s.namedModel(r)
		if err != nil {
			return err
		}
		model, err := s.modelView(ctx, obj)
		if err != nil {
			return err
		}
		if model.Phase != "Ready" || !servedModelPattern.MatchString(model.ServedModel) {
			return problem(409, "MODEL_NOT_READY", "model is not ready on the supported internal gateway")
		}
		rendered, err := newBenchmarkJob(id, model, input, digest, s.nodeHourlyPrice, s.inferenceKey != "")
		if err != nil {
			return err
		}
		job, err = jobs.Create(ctx, rendered, metav1.CreateOptions{FieldValidation: metav1.FieldValidationStrict})
		if apierrors.IsAlreadyExists(err) {
			job, err = jobs.Get(ctx, id, metav1.GetOptions{})
		}
		if err != nil {
			return err
		}
	} else if err != nil {
		return err
	}
	if job.GetLabels()["app.kubernetes.io/managed-by"] != "token-factory" || job.GetAnnotations()[annotation+"request"] != digest {
		return problem(409, "IDEMPOTENCY_CONFLICT", "the run ID is already reserved for a different benchmark")
	}
	view, err := benchmarkStatus(job)
	if err != nil {
		return err
	}
	w.Header().Set("Location", benchPath(id))
	jsonReply(w, 202, view)
	return nil
}

func benchmarkStatus(job *unstructured.Unstructured) (benchmarkView, error) {
	a := job.GetAnnotations()
	generation, err := strconv.ParseInt(a[annotation+"generation"], 10, 64)
	if err != nil || generation < 1 || a[annotation+"uid"] == "" || a[annotation+"model"] == "" {
		return benchmarkView{}, fmt.Errorf("Job %s is missing its model snapshot", job.GetName())
	}
	view := benchmarkView{ID: job.GetName(), Namespace: modelNamespace, ModelName: a[annotation+"model"], ModelUID: a[annotation+"uid"], ModelGeneration: generation, Phase: "Queued", CreatedAt: job.GetCreationTimestamp().Time}
	if a[annotation+"recipe"] != "" {
		view.Recipe = &recipeRef{a[annotation+"recipe"], a[annotation+"version"]}
	}
	if err := json.Unmarshal([]byte(a[annotation+"parameters"]), &view.Parameters); err != nil {
		return view, err
	}
	if raw := a[annotation+"configuration"]; raw != "" {
		if err := json.Unmarshal([]byte(raw), &view.Configuration); err != nil {
			return view, err
		}
	}
	if nestedInt(job.Object, "status", "active") > 0 {
		view.Phase = "Running"
	}
	for _, value := range nestedSlice(job.Object, "status", "conditions") {
		c := object(value)
		if nestedString(c, "status") != "True" {
			continue
		}
		switch nestedString(c, "type") {
		case "Complete":
			view.Phase = "Succeeded"
		case "Failed":
			view.Phase = "Failed"
			view.Reason, view.Message = nestedString(c, "reason"), nestedString(c, "message")
		}
	}
	return view, nil
}

func (s *server) benchmarkJob(r *http.Request) (*unstructured.Unstructured, error) {
	id := r.PathValue("id")
	if !benchIDPattern.MatchString(id) {
		return nil, problem(404, "BENCHMARK_NOT_FOUND", "invalid benchmark ID")
	}
	job, err := s.resource(jobGVR, benchmarkNamespace).Get(r.Context(), id, metav1.GetOptions{})
	if err != nil {
		return nil, err
	}
	if job.GetLabels()["app.kubernetes.io/managed-by"] != "token-factory" {
		return nil, problem(404, "BENCHMARK_NOT_FOUND", "benchmark is not managed by Token Factory")
	}
	return job, nil
}

func (s *server) getBenchmark(w http.ResponseWriter, r *http.Request) error {
	job, err := s.benchmarkJob(r)
	if err != nil {
		return err
	}
	view, err := benchmarkStatus(job)
	if err != nil {
		return err
	}
	jsonReply(w, 200, view)
	return nil
}

func (s *server) listBenchmarks(w http.ResponseWriter, r *http.Request) error {
	jobs, err := s.resource(jobGVR, benchmarkNamespace).List(r.Context(), metav1.ListOptions{LabelSelector: benchmarkLabel})
	if err != nil {
		return err
	}
	items := make([]benchmarkView, 0, len(jobs.Items))
	for i := range jobs.Items {
		view, err := benchmarkStatus(&jobs.Items[i])
		if err != nil {
			return err
		}
		items = append(items, view)
	}
	sort.Slice(items, func(i, j int) bool { return items[i].CreatedAt.After(items[j].CreatedAt) })
	jsonReply(w, 200, map[string]any{"items": items})
	return nil
}

type reportInput struct {
	Benchmarks []struct {
		Duration float64 `json:"duration"`
		Metrics  struct {
			Requests *struct{ Successful, Errored, Incomplete int64 } `json:"request_totals"`
			Tokens   *struct {
				Successful struct {
					Total *float64 `json:"total_sum"`
				}
			} `json:"output_token_count"`
			TTFT percentile `json:"time_to_first_token_ms"`
			TPOT percentile `json:"time_per_output_token_ms"`
		} `json:"metrics"`
	} `json:"benchmarks"`
}
type percentile struct {
	Successful struct{ Percentiles struct{ P95 *float64 } }
}

func summarizeReport(data []byte) (map[string]any, float64, int64, error) {
	var report reportInput
	if err := json.Unmarshal(data, &report); err != nil {
		return nil, 0, 0, err
	}
	if len(report.Benchmarks) != 1 {
		return nil, 0, 0, fmt.Errorf("expected exactly one GuideLLM benchmark")
	}
	b := report.Benchmarks[0]
	m := b.Metrics
	if b.Duration <= 0 || m.Requests == nil || m.Tokens == nil || m.Tokens.Successful.Total == nil ||
		m.Requests.Successful < 0 || m.Requests.Errored < 0 || m.Requests.Incomplete < 0 {
		return nil, 0, 0, fmt.Errorf("report is missing valid duration, request totals or successful token counts")
	}
	value := *m.Tokens.Successful.Total
	if value < 0 || value >= float64(math.MaxInt64) || value != math.Trunc(value) {
		return nil, 0, 0, fmt.Errorf("invalid successful output token count")
	}
	return map[string]any{"seconds": b.Duration, "successfulRequests": m.Requests.Successful, "erroredRequests": m.Requests.Errored,
		"incompleteRequests": m.Requests.Incomplete, "outputTokens": int64(value), "outputTokensPerSecond": value / b.Duration,
		"ttftP95Ms": m.TTFT.Successful.Percentiles.P95, "tpotP95Ms": m.TPOT.Successful.Percentiles.P95}, b.Duration, int64(value), nil
}

func readReport(directory, id string) ([]byte, error) {
	root, err := os.OpenRoot(directory)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	file, err := root.Open(id + ".json")
	if err != nil {
		return nil, err
	}
	defer file.Close()
	const maxBytes = 64 << 20
	stat, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if !stat.Mode().IsRegular() || stat.Size() > maxBytes {
		return nil, fmt.Errorf("expected regular report file of at most 64 MiB")
	}
	data, err := io.ReadAll(io.LimitReader(file, maxBytes+1))
	if len(data) > maxBytes {
		return nil, fmt.Errorf("report exceeds 64 MiB")
	}
	return data, err
}

func (s *server) attribution(ctx context.Context, view benchmarkView) (string, error) {
	model, err := s.resource(modelGVR, modelNamespace).Get(ctx, view.ModelName, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return "unverified", nil
	}
	if err != nil {
		return "", err
	}
	if string(model.GetUID()) == view.ModelUID && model.GetGeneration() == view.ModelGeneration {
		return "generationUnchangedAtRead", nil
	}
	return "unverified", nil
}

func (s *server) getReport(w http.ResponseWriter, r *http.Request) error {
	job, err := s.benchmarkJob(r)
	if err != nil {
		return err
	}
	view, err := benchmarkStatus(job)
	if err != nil {
		return err
	}
	if view.Phase != "Succeeded" {
		return problem(409, "REPORT_UNAVAILABLE", "benchmark did not complete successfully")
	}
	data, err := readReport(s.reports, view.ID)
	if err != nil {
		return problem(502, "REPORT_READ_FAILED", err.Error())
	}
	summary, seconds, tokens, err := summarizeReport(data)
	if err != nil {
		return problem(502, "INVALID_REPORT", err.Error())
	}
	price, err := strconv.ParseFloat(job.GetAnnotations()[annotation+"node-hourly-price"], 64)
	if err != nil || price < 0 || math.IsNaN(price) || math.IsInf(price, 0) {
		return problem(502, "INVALID_REPORT_PRICE", "invalid benchmark price snapshot")
	}
	var cost map[string]any
	if price > 0 && tokens > 0 {
		total := price * seconds / 3600
		cost = map[string]any{"source": "configuredSingleNodePrice", "currency": "USD", "nodeHourlyPrice": price, "estimatedNodeCost": total, "usdPerMillionOutputTokens": total / float64(tokens) * 1_000_000}
	}
	attribution, err := s.attribution(r.Context(), view)
	if err != nil {
		return err
	}
	var raw any
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	if err := decoder.Decode(&raw); err != nil {
		return problem(502, "INVALID_REPORT", err.Error())
	}
	raw = removeBenchmarkCredentials(raw, s.inferenceKey)
	jsonReply(w, 200, map[string]any{"target": view, "attribution": attribution, "summary": summary, "cost": cost, "raw": raw})
	return nil
}

func priceFromEnv() (float64, error) {
	configured := os.Getenv("POC_NODE_HOURLY_USD")
	if configured == "" {
		return 0, nil
	}
	price, err := strconv.ParseFloat(configured, 64)
	if err != nil || price <= 0 || math.IsNaN(price) || math.IsInf(price, 0) {
		return 0, fmt.Errorf("POC_NODE_HOURLY_USD must be a positive finite amount")
	}
	return price, nil
}

func removeBenchmarkCredentials(value any, token string) any {
	switch items := value.(type) {
	case map[string]any:
		for key, item := range items {
			switch strings.ToLower(key) {
			case "api_key", "apikey", "authorization":
				items[key] = "[redacted]"
			default:
				items[key] = removeBenchmarkCredentials(item, token)
			}
		}
	case []any:
		for i, item := range items {
			items[i] = removeBenchmarkCredentials(item, token)
		}
	case string:
		if token != "" {
			return strings.ReplaceAll(items, token, "[redacted]")
		}
	}
	return value
}
