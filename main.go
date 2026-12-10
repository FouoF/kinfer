package main

import (
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"mime"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/client-go/dynamic"
	coreclient "k8s.io/client-go/kubernetes/typed/core/v1"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"
)

//go:embed ui/* api/openapi.yaml deploy/manifests/inference-service.yaml deploy/manifests/epp-tls.yaml benchmarks/guidellm.yaml
var assets embed.FS

const modelNamespace = "model-serving"

type server struct {
	kube                             dynamic.Interface
	http                             *http.Client
	prom, openCost, gateway, reports string
	nodeHourlyPrice                  float64
	activity                         observations
	inferenceClient                  *http.Client
	inferenceKey                     string
	plannerURL                       string
	gpuDryRun                        *gpuDryRunClient
	preflight                        *http.Client
	registryOverride                 map[string]runtimeRegistry
	recipeFixture                    func(context.Context, string) ([]byte, bool, error)
	configFixture                    func(context.Context, modelSource) ([]byte, error)
	memoryFixture                    func(context.Context, string, int64) (memoryEstimate, error)
	core                             rest.Interface
}

type apiError struct {
	Status   int    `json:"-"`
	Code     string `json:"code"`
	Message  string `json:"message"`
	Resource string `json:"resource,omitempty"`
	Step     string `json:"step,omitempty"`
}

func (e *apiError) Error() string { return e.Message }

func problem(status int, code, message string) error {
	return &apiError{Status: status, Code: code, Message: message}
}

func jsonReply(w http.ResponseWriter, status int, body any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(body); err != nil {
		log.Printf("write response: %v", err)
	}
}

func decode(w http.ResponseWriter, r *http.Request, value any) error {
	media, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || media != "application/json" {
		return problem(415, "UNSUPPORTED_MEDIA_TYPE", "Content-Type must be application/json")
	}
	reader := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16384))
	reader.DisallowUnknownFields()
	if err := reader.Decode(value); err != nil {
		return problem(400, "INVALID_JSON", err.Error())
	}
	if reader.Decode(new(any)) != io.EOF {
		return problem(400, "INVALID_JSON", "expected one JSON object")
	}
	return nil
}

type endpoint func(http.ResponseWriter, *http.Request) error

func (s *server) routes() http.Handler {
	mux := http.NewServeMux()
	add := func(pattern string, fn endpoint) {
		mux.HandleFunc(pattern, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Cache-Control", "no-store")
			if ns := r.PathValue("ns"); ns != "" && ns != modelNamespace {
				writeError(w, problem(404, "NAMESPACE_NOT_FOUND", "model namespace is not configured"))
				return
			}
			if err := fn(w, r); err != nil {
				writeError(w, err)
			}
		})
	}
	root := "/api/v1"
	ns := root + "/namespaces/{ns}"
	models := ns + "/models"
	model := models + "/{name}"
	bench := ns + "/benchmarks"
	add("GET "+root+"/recipes", s.listRecipes)
	add("GET "+root+"/catalog/{provider}/models", listCatalog)
	add("GET "+root+"/catalog/{provider}/model", getCatalogModel)
	add("GET "+root+"/keys", s.listKeys)
	add("POST "+root+"/keys", s.createKey)
	add("DELETE "+root+"/keys/{id}", s.revokeKey)
	add("GET "+models, s.listModels)
	add("POST "+models, s.createModel)
	add("POST "+models+"/preview", s.previewModel)
	add("GET "+model, s.getModel)
	add("DELETE "+model, s.deleteModel)
	add("PUT "+model, s.changeModel)
	add("POST "+model+"/power", s.powerModel)
	add("POST "+model+"/verify", s.verifyModel)
	add("POST "+model+"/playground", s.playground)
	add("GET "+model+"/diagnostics", s.requestDiagnostics)
	add("GET "+model+"/instances/{pod}/logs", s.instanceLog)
	add("GET "+model+"/instances", s.listInstances)
	add("GET "+root+"/gpus", s.listGPUs)
	add("POST "+model+"/benchmarks", s.createBenchmark)
	add("GET "+bench, s.listBenchmarks)
	add("GET "+bench+"/{id}", s.getBenchmark)
	add("GET "+bench+"/{id}/report", s.getReport)
	add("GET "+model+"/metrics", s.modelMetrics)
	add("GET "+model+"/usage", s.gatewayUsage)
	add("GET "+root+"/costs", s.costs)
	mux.HandleFunc("GET /api/openapi.yaml", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/yaml")
		data, _ := assets.ReadFile("api/openapi.yaml")
		_, _ = w.Write(data)
	})
	mux.HandleFunc("/api/", func(w http.ResponseWriter, r *http.Request) {
		writeError(w, problem(404, "NOT_FOUND", "API route not found"))
	})
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	})
	frontend, err := fs.Sub(assets, "ui")
	if err != nil {
		panic(err)
	}
	static := http.FileServer(http.FS(frontend))
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		static.ServeHTTP(w, r)
	})
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Content-Security-Policy", "default-src 'self'; img-src 'self' https://huggingface.co https://*.huggingface.co https://*.hf.co https://modelscope.cn https://*.modelscope.cn https://modelscope.ai https://*.modelscope.ai https://*.githubusercontent.com https://img.alicdn.com; frame-ancestors 'none'; base-uri 'none'")
		mux.ServeHTTP(w, r)
	})
}

func writeError(w http.ResponseWriter, err error) {
	var reply *apiError
	switch {
	case errors.As(err, &reply):
	case apierrors.IsNotFound(err):
		reply = &apiError{Status: 404, Code: "NOT_FOUND", Message: err.Error()}
	case apierrors.IsAlreadyExists(err), apierrors.IsConflict(err):
		reply = &apiError{Status: 409, Code: "RESOURCE_CONFLICT", Message: err.Error()}
	case apierrors.IsInvalid(err), apierrors.IsBadRequest(err):
		reply = &apiError{Status: 422, Code: "KUBERNETES_VALIDATION_FAILED", Message: err.Error()}
	default:
		log.Printf("request failed: %v", err)
		reply = &apiError{Status: 502, Code: "UPSTREAM_ERROR", Message: "upstream request failed: " + err.Error()}
	}
	jsonReply(w, reply.Status, map[string]any{"error": reply})
}

func env(key, value string) string {
	if configured := os.Getenv(key); configured != "" {
		return configured
	}
	return value
}

func main() {
	var cfg *rest.Config
	var err error
	if kubeconfig := os.Getenv("KUBECONFIG"); kubeconfig != "" {
		// Require an explicit kubeconfig for local runs to avoid using the current context inadvertently.
		cfg, err = clientcmd.BuildConfigFromFlags("", kubeconfig)
	} else {
		cfg, err = rest.InClusterConfig()
	}
	if err != nil {
		log.Fatal(err)
	}
	cfg.Timeout = 12 * time.Second
	kube, err := dynamic.NewForConfig(cfg)
	if err != nil {
		log.Fatal(err)
	}
	core, err := coreclient.NewForConfig(cfg)
	if err != nil {
		log.Fatal(err)
	}
	s := &server{
		core: core.RESTClient(),
		kube: kube, http: &http.Client{Timeout: 12 * time.Second},
		inferenceClient: &http.Client{Timeout: 40 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }},
		inferenceKey:    os.Getenv("GATEWAY_INTERNAL_KEY"),
		prom:            env("PROMETHEUS_URL", "http://factory-monitor-prometheus.monitoring.svc.cluster.local:9090"),
		openCost:        env("OPENCOST_URL", "http://opencost.opencost.svc.cluster.local:9003"),
		gateway:         env("GATEWAY_URL", "http://token-factory.agentgateway-system.svc.cluster.local"),
		reports:         env("REPORT_DIRECTORY", "/results"),
	}
	for _, address := range []string{s.prom, s.openCost, s.gateway} {
		u, err := url.Parse(address)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil || (u.Path != "" && u.Path != "/") || u.RawQuery != "" || u.Fragment != "" || strings.Contains(address, ",") {
			log.Fatalf("expected HTTP service origin, got %q", address)
		}
	}
	s.plannerURL = strings.TrimRight(os.Getenv("TOKEN_FACTORY_PLANNER_URL"), "/")
	if s.plannerURL != "" {
		u, err := url.Parse(s.plannerURL)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil || (u.Path != "" && u.Path != "/") || u.RawQuery != "" || u.Fragment != "" {
			log.Fatalf("expected HTTP service origin, got %q", s.plannerURL)
		}
	}
	if address := os.Getenv("TOKEN_FACTORY_GPU_DRY_RUN_URL"); address != "" {
		s.gpuDryRun, err = newGPUDryRunClient(address, os.Getenv("TOKEN_FACTORY_GPU_DRY_RUN_CA_FILE"), cfg.BearerTokenFile)
		if err != nil {
			log.Fatal(err)
		}
	}
	s.preflight = &http.Client{Timeout: 20 * time.Second, CheckRedirect: func(req *http.Request, via []*http.Request) error {
		if len(via) >= 4 || req.URL.Scheme != "https" || req.URL.Host != via[0].URL.Host {
			return http.ErrUseLastResponse
		}
		return nil
	}}
	s.prom, s.openCost, s.gateway = strings.TrimRight(s.prom, "/"), strings.TrimRight(s.openCost, "/"), strings.TrimRight(s.gateway, "/")
	s.nodeHourlyPrice, err = priceFromEnv()
	if err != nil {
		log.Fatal(err)
	}
	httpServer := &http.Server{Addr: env("LISTEN_ADDR", "127.0.0.1:8080"), Handler: s.routes(), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 20 * time.Second, WriteTimeout: 45 * time.Second, IdleTimeout: time.Minute}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go s.backgroundProbes(ctx)
	go func() {
		<-ctx.Done()
		shutdown, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := httpServer.Shutdown(shutdown); err != nil {
			log.Print(err)
		}
	}()
	log.Printf("Token Factory listening at %s", httpServer.Addr)
	if err := httpServer.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		log.Fatal(fmt.Errorf("listen: %w", err))
	}
}
