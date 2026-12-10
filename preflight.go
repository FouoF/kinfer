package main

import (
	"bytes"
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"sigs.k8s.io/yaml"
)

//go:embed runtime/vllm/*.json
var runtimeRegistries embed.FS

const (
	defaultRuntimeImage = "ghcr.io/llm-d/llm-d-cuda:v0.9.0"
	vllmRecipeRoot      = "https://raw.githubusercontent.com/vllm-project/vllm/main/recipes/models/"
	vllmRecipeMirror    = "https://raw.githubusercontent.com/vllm-project/recipes/main/models/"
	parameterSourceKey  = annotation + "parameter-source"
)

type archCapability struct {
	TextGeneration bool `json:"textGeneration"`
	Pooling        bool `json:"pooling"`
	Multimodal     bool `json:"multimodal"`
}

func (c archCapability) servesChat() bool { return c.TextGeneration || c.Multimodal }

type runtimeRegistry struct {
	Image         string                    `json:"image"`
	VLLMVersion   string                    `json:"vllmVersion"`
	Generator     string                    `json:"generator"`
	Architectures map[string]archCapability `json:"architectures"`
	Removed       map[string]string         `json:"removed"`
}

type preflightFinding struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type preparedRuntime struct {
	Image        string            `json:"image,omitempty"`
	VLLMVersion  string            `json:"vllmVersion,omitempty"`
	Args         []string          `json:"args"`
	Env          map[string]string `json:"env,omitempty"`
	Architecture string            `json:"architecture,omitempty"`
	Capabilities *archCapability   `json:"capabilities,omitempty"`
}

type memoryEstimate struct {
	Status              string  `json:"status"`
	Source              string  `json:"source,omitempty"`
	ModelMemoryGiB      float64 `json:"modelMemoryGiB,omitempty"`
	ActivationMemoryGiB float64 `json:"activationMemoryGiB,omitempty"`
	PerTokenKVBytes     int64   `json:"perTokenKVBytes,omitempty"`
	Message             string  `json:"message,omitempty"`
}

type preflightReport struct {
	Status          string               `json:"status"`
	ParameterSource string               `json:"parameterSource"`
	Runtime         preparedRuntime      `json:"runtime"`
	Findings        []preflightFinding   `json:"findings,omitempty"`
	Memory          *memoryEstimate      `json:"memory,omitempty"`
	Scheduling      *schedulingPreflight `json:"scheduling,omitempty"`
}

type modelConfigFile struct {
	Architectures []string `json:"architectures"`
	ModelType     string   `json:"model_type"`
}

type vllmRecipeFile struct {
	Model struct {
		ModelID         string          `json:"model_id"`
		MinVLLMVersion  string          `json:"min_vllm_version"`
		DockerImage     json.RawMessage `json:"docker_image"`
		BaseArgs        []string        `json:"base_args"`
		BaseEnv         map[string]any  `json:"base_env"`
		DefaultFrontend string          `json:"default_frontend"`
	} `json:"model"`
	Features map[string]struct {
		Args []string `json:"args"`
	} `json:"features"`
	OptInFeatures []string `json:"opt_in_features"`
	Variants      map[string]struct {
		ModelID       string  `json:"model_id"`
		Precision     string  `json:"precision"`
		VRAMMinimumGB float64 `json:"vram_minimum_gb"`
	} `json:"variants"`
}

func knownRegistries() (map[string]runtimeRegistry, error) {
	entries, err := fs.ReadDir(runtimeRegistries, "runtime/vllm")
	if err != nil {
		return nil, err
	}
	out := map[string]runtimeRegistry{}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		data, err := runtimeRegistries.ReadFile("runtime/vllm/" + entry.Name())
		if err != nil {
			return nil, err
		}
		var registry runtimeRegistry
		if err := json.Unmarshal(data, &registry); err != nil {
			return nil, fmt.Errorf("%s: %w", entry.Name(), err)
		}
		if registry.Image == "" || len(registry.Architectures) == 0 {
			return nil, fmt.Errorf("%s: registry snapshot is empty", entry.Name())
		}
		out[registry.Image] = registry
	}
	if _, ok := out[defaultRuntimeImage]; !ok {
		return nil, fmt.Errorf("missing registry snapshot for %s", defaultRuntimeImage)
	}
	return out, nil
}

func (s *server) registryCatalog() (map[string]runtimeRegistry, error) {
	if s.registryOverride != nil {
		return s.registryOverride, nil
	}
	return knownRegistries()
}

func recipeFilePath(modelID string) string {
	org, name, _ := strings.Cut(modelID, "/")
	return url.PathEscape(org) + "/" + url.PathEscape(name) + ".yaml"
}

func configURL(src modelSource) string {
	parts := strings.Split(src.Model, "/")
	modelPath := url.PathEscape(parts[0]) + "/" + url.PathEscape(parts[1])
	revision := url.PathEscape(src.Revision)
	if src.Provider == "modelscope" {
		return "https://modelscope.cn/models/" + modelPath + "/resolve/" + revision + "/config.json"
	}
	return "https://huggingface.co/" + modelPath + "/raw/" + revision + "/config.json"
}

func (s *server) preflightGet(ctx context.Context, rawURL string) ([]byte, int, error) {
	parsed, err := url.Parse(rawURL)
	if err != nil || parsed.Scheme != "https" || parsed.User != nil {
		return nil, 0, fmt.Errorf("refusing model metadata URL")
	}
	switch parsed.Host {
	case "huggingface.co", "modelscope.cn", "www.modelscope.cn", "raw.githubusercontent.com":
	default:
		return nil, 0, fmt.Errorf("refusing model metadata host %s", parsed.Host)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, parsed.String(), nil)
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("User-Agent", "token-factory")
	resp, err := s.preflight.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	if err != nil {
		return nil, resp.StatusCode, err
	}
	return body, resp.StatusCode, nil
}

func (s *server) fetchRecipe(ctx context.Context, modelID string) ([]byte, bool, error) {
	var last error
	for _, root := range []string{vllmRecipeRoot, vllmRecipeMirror} {
		body, status, err := s.preflightGet(ctx, root+recipeFilePath(modelID))
		if err != nil {
			last = err
			continue
		}
		if status == http.StatusNotFound {
			continue
		}
		if status != http.StatusOK {
			return nil, false, problem(502, "RECIPE_LOOKUP_FAILED", fmt.Sprintf("读取 vLLM 配方时上游返回 %d", status))
		}
		return body, true, nil
	}
	if last != nil {
		return nil, false, problem(502, "RECIPE_LOOKUP_FAILED", "读取 vLLM 配方失败")
	}
	return nil, false, nil
}

func (s *server) fetchConfig(ctx context.Context, src modelSource) ([]byte, error) {
	body, status, err := s.preflightGet(ctx, configURL(src))
	if err != nil {
		return nil, err
	}
	if status != http.StatusOK {
		return nil, fmt.Errorf("config.json 返回 %d", status)
	}
	return body, nil
}

func (s *server) loadRecipe(ctx context.Context, modelID string) ([]byte, bool, error) {
	if s.recipeFixture != nil {
		return s.recipeFixture(ctx, modelID)
	}
	return s.fetchRecipe(ctx, modelID)
}

func (s *server) loadConfig(ctx context.Context, src modelSource) ([]byte, error) {
	if s.configFixture != nil {
		return s.configFixture(ctx, src)
	}
	return s.fetchConfig(ctx, src)
}

func parseRecipe(data []byte) (vllmRecipeFile, error) {
	converted, err := yaml.YAMLToJSON(data)
	if err != nil {
		return vllmRecipeFile{}, err
	}
	var recipe vllmRecipeFile
	if err := json.Unmarshal(converted, &recipe); err != nil {
		return vllmRecipeFile{}, err
	}
	return recipe, nil
}

func normalizeImage(image string) string {
	slash := strings.Index(image, "/")
	if slash < 0 {
		return "docker.io/library/" + image
	}
	host := image[:slash]
	if host != "localhost" && !strings.Contains(host, ".") && !strings.Contains(host, ":") {
		return "docker.io/" + image
	}
	return image
}

func recipeImage(raw json.RawMessage) (string, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || string(trimmed) == "null" {
		return "", false
	}
	var text string
	if json.Unmarshal(trimmed, &text) == nil && text != "" {
		return normalizeImage(text), false
	}
	var images map[string]string
	if json.Unmarshal(trimmed, &images) == nil && images["nvidia"] != "" {
		return normalizeImage(images["nvidia"]), true
	}
	return "", false
}

func recipeArgs(recipe vllmRecipeFile) []string {
	args := append([]string{}, recipe.Model.BaseArgs...)
	skip := map[string]bool{}
	for _, name := range recipe.OptInFeatures {
		skip[name] = true
	}
	names := make([]string, 0, len(recipe.Features))
	for name := range recipe.Features {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		if skip[name] {
			continue
		}
		args = append(args, recipe.Features[name].Args...)
	}
	return args
}

func recipeEnv(recipe vllmRecipeFile) map[string]string {
	env := map[string]string{}
	for key, value := range recipe.Model.BaseEnv {
		if text := strings.TrimSpace(fmt.Sprint(value)); text != "" && text != "<nil>" {
			env[key] = text
		}
	}
	if recipe.Model.DefaultFrontend == "rust" {
		if _, ok := env["VLLM_USE_RUST_FRONTEND"]; !ok {
			env["VLLM_USE_RUST_FRONTEND"] = "1"
		}
	}
	if len(env) == 0 {
		return nil
	}
	return env
}

func formatVLLMArgs(args []string) string {
	parts := make([]string, len(args))
	for i, arg := range args {
		if arg == "" || strings.ContainsAny(arg, " \t\n\"'\\") {
			parts[i] = strconv.Quote(arg)
		} else {
			parts[i] = arg
		}
	}
	return strings.Join(parts, " ")
}

func selectVariant(recipe vllmRecipeFile, modelID string) (string, float64, bool) {
	names := make([]string, 0, len(recipe.Variants))
	for name := range recipe.Variants {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		variant := recipe.Variants[name]
		if variant.ModelID == modelID {
			return name, variant.VRAMMinimumGB, true
		}
	}
	if recipe.Model.ModelID == modelID {
		if variant, ok := recipe.Variants["bf16"]; ok && variant.ModelID == "" {
			return "bf16", variant.VRAMMinimumGB, true
		}
	}
	return "", 0, false
}

func (s *server) prepareRuntime(ctx context.Context, input createModelRequest) (*preflightReport, error) {
	registries, err := s.registryCatalog()
	if err != nil {
		return nil, err
	}
	recipeBody, found, err := s.loadRecipe(ctx, input.Source.Model)
	if err != nil {
		return nil, err
	}
	configBody, configErr := s.loadConfig(ctx, *input.Source)
	var config modelConfigFile
	if configErr == nil {
		configErr = json.Unmarshal(configBody, &config)
	}
	report := &preflightReport{Status: "ready", Runtime: preparedRuntime{Args: []string{}}}
	var recipe vllmRecipeFile
	if found {
		recipe, err = parseRecipe(recipeBody)
		if err != nil {
			return nil, problem(422, "RECIPE_INVALID", "vLLM 配方无法解析")
		}
		image, nvidiaDefault := recipeImage(recipe.Model.DockerImage)
		if image == "" {
			image = defaultRuntimeImage
			report.Findings = append(report.Findings, preflightFinding{Code: "RUNTIME_IMAGE_DEFAULTED", Message: "配方没有给出 NVIDIA 镜像，继续使用集群默认运行时 " + defaultRuntimeImage + "。"})
		} else if nvidiaDefault {
			report.Findings = append(report.Findings, preflightFinding{Code: "NVIDIA_IMAGE_SELECTED", Message: "配方按 NVIDIA 镜像选择 " + image + "。"})
		}
		report.ParameterSource = "vllm-recipe"
		report.Runtime.Image = image
		report.Runtime.VLLMVersion = recipe.Model.MinVLLMVersion
		report.Runtime.Args = recipeArgs(recipe)
		report.Runtime.Env = recipeEnv(recipe)
		message := "使用 vLLM 配方 " + input.Source.Model
		if recipe.Model.MinVLLMVersion != "" {
			message += "，最低 vLLM " + recipe.Model.MinVLLMVersion
		}
		report.Findings = append(report.Findings, preflightFinding{Code: "VLLM_RECIPE", Message: message + "。"})
		if name, vram, ok := selectVariant(recipe, input.Source.Model); ok && vram > 0 {
			report.Findings = append(report.Findings, preflightFinding{Code: "RECIPE_VARIANT", Message: fmt.Sprintf("配方变体 %s 记录的显存下限是 %.0f GB。", name, vram)})
		}
	} else {
		report.ParameterSource = "vllm-defaults"
		report.Findings = append(report.Findings, preflightFinding{
			Code:    "VLLM_DEFAULTS",
			Message: "没有对应的 vLLM 配方。max-model-len、dtype、gpu-memory-utilization 和 enforce-eager 都留给 vLLM 自己的默认值（dtype 为 auto，gpu-memory-utilization 为 0.9）。",
		})
	}
	if configErr != nil {
		if !found {
			return nil, problem(422, "METADATA_INSUFFICIENT", "读不到该版本的 config.json，无法确认 vLLM 架构，因此不会套用内置小模型参数。")
		}
		report.Findings = append(report.Findings, preflightFinding{Code: "CONFIG_UNAVAILABLE", Message: "读不到该版本的 config.json，架构兼容性暂不判断。"})
	} else if len(config.Architectures) == 0 {
		if !found {
			return nil, problem(422, "METADATA_INSUFFICIENT", "config.json 没有 architectures，无法确认 vLLM 架构。")
		}
		report.Findings = append(report.Findings, preflightFinding{Code: "CONFIG_UNAVAILABLE", Message: "config.json 没有 architectures，架构兼容性暂不判断。"})
	} else if err := matchRuntime(registries, report, config.Architectures); err != nil {
		return nil, err
	}
	return report, nil
}

func matchRuntime(registries map[string]runtimeRegistry, report *preflightReport, architectures []string) error {
	image := report.Runtime.Image
	if image == "" {
		image = defaultRuntimeImage
	}
	registry, ok := registries[image]
	if !ok {
		report.Findings = append(report.Findings, preflightFinding{
			Code:    "REGISTRY_METADATA_MISSING",
			Message: "镜像 " + image + " 还没有 Model Registry 清单。在该镜像里运行 tools/extract_vllm_registry.py 后才能确认架构是否已注册。这次仍按已解析的参数生成清单。",
		})
		report.Runtime.Architecture = architectures[0]
		return nil
	}
	if report.Runtime.VLLMVersion == "" {
		report.Runtime.VLLMVersion = registry.VLLMVersion
	}
	for _, arch := range architectures {
		capability, registered := registry.Architectures[arch]
		if !registered || !capability.servesChat() {
			continue
		}
		report.Runtime.Architecture = arch
		copied := capability
		report.Runtime.Capabilities = &copied
		return nil
	}
	arch := strings.Join(architectures, ", ")
	if removed, ok := registry.Removed[architectures[0]]; ok {
		return problem(422, "RUNTIME_INCOMPATIBLE", fmt.Sprintf("架构 %s 在 vLLM %s 之后已从 %s 移除。", arch, removed, image))
	}
	for _, name := range architectures {
		if capability, registered := registry.Architectures[name]; registered && !capability.servesChat() {
			return problem(422, "RUNTIME_INCOMPATIBLE", fmt.Sprintf("架构 %s 在 %s（vLLM %s）里不是文本生成模型。", name, image, registry.VLLMVersion))
		}
	}
	return problem(422, "RUNTIME_INCOMPATIBLE", fmt.Sprintf("运行时 %s（vLLM %s）没有注册架构 %s。", image, registry.VLLMVersion, arch))
}

func (s *server) estimateMemory(ctx context.Context, modelID string, tp int64) memoryEstimate {
	if s.memoryFixture != nil {
		estimate, err := s.memoryFixture(ctx, modelID, tp)
		if err != nil {
			return memoryEstimate{Status: "unavailable", Message: "llm-d-planner 没有返回显存估算。"}
		}
		return estimate
	}
	if s.plannerURL == "" {
		return memoryEstimate{Status: "not_configured", Message: "未配置 TOKEN_FACTORY_PLANNER_URL，尚未调用 llm-d-planner。"}
	}
	info, infoErr := s.plannerPost(ctx, "/api/v1/model-info", map[string]any{"model_id": modelID})
	calc, calcErr := s.plannerPost(ctx, "/api/v1/calculate", map[string]any{
		"model_id": modelID, "tp": tp, "batch_size": 1, "gpu_mem_util": 0.9,
	})
	estimate := memoryEstimate{Status: "estimated", Source: "llm-d-planner"}
	if infoErr == nil {
		estimate.ModelMemoryGiB = numberAt(info, "model_memory_gb")
		estimate.ActivationMemoryGiB = numberAt(info, "activation_memory", "activation_memory_gb")
	}
	if calcErr == nil {
		if estimate.ModelMemoryGiB == 0 {
			estimate.ModelMemoryGiB = numberAt(calc, "model_memory_gb")
		}
		if estimate.ActivationMemoryGiB == 0 {
			estimate.ActivationMemoryGiB = numberAt(calc, "activation_memory_gb")
		}
		estimate.PerTokenKVBytes = int64(numberAt(calc, "kv_cache_detail", "per_token_memory_bytes"))
	}
	if infoErr != nil && calcErr != nil {
		log.Printf("planner estimate: %v", infoErr)
		return memoryEstimate{Status: "unavailable", Message: "调用 llm-d-planner 失败，显存占用暂缺。"}
	}
	if estimate.ModelMemoryGiB == 0 && estimate.PerTokenKVBytes == 0 {
		return memoryEstimate{Status: "unavailable", Message: "llm-d-planner 没有返回可用的显存数字。"}
	}
	return estimate
}

func numberAt(body map[string]any, path ...string) float64 {
	var current any = body
	for _, key := range path {
		object, ok := current.(map[string]any)
		if !ok {
			return 0
		}
		current = object[key]
	}
	switch value := current.(type) {
	case float64:
		return value
	case json.Number:
		parsed, _ := value.Float64()
		return parsed
	default:
		return 0
	}
}

type plannerResponseError struct {
	path   string
	status int
	detail string
}

func (e *plannerResponseError) Error() string {
	return fmt.Sprintf("planner %s returned HTTP %d", e.path, e.status)
}

func (s *server) plannerPost(ctx context.Context, path string, payload any) (map[string]any, error) {
	encoded, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.plannerURL+path, bytes.NewReader(encoded))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("User-Agent", "token-factory")
	resp, err := s.preflight.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		var body struct {
			Detail string `json:"detail"`
		}
		_ = json.NewDecoder(io.LimitReader(resp.Body, 4096)).Decode(&body)
		return nil, &plannerResponseError{path: path, status: resp.StatusCode, detail: body.Detail}
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	if err != nil {
		return nil, err
	}
	decoded := map[string]any{}
	if err := json.Unmarshal(body, &decoded); err != nil {
		return nil, err
	}
	return decoded, nil
}

func annotateParameterSource(model *unstructured.Unstructured, source string) {
	meta := model.GetAnnotations()
	if meta == nil {
		meta = map[string]string{}
	}
	meta[parameterSourceKey] = source
	model.SetAnnotations(meta)
}

func applyPreparedRuntime(model *unstructured.Unstructured, report *preflightReport) error {
	annotateParameterSource(model, report.ParameterSource)
	containers := nestedSlice(model.Object, "spec", "template", "containers")
	for _, item := range containers {
		container := object(item)
		if container["name"] != "main" {
			continue
		}
		if report.ParameterSource == "vllm-recipe" && report.Runtime.Image != "" {
			container["image"] = report.Runtime.Image
		}
		env := nestedSlice(container, "env")
		env = withoutNamed(env, "VLLM_ADDITIONAL_ARGS")
		if len(report.Runtime.Args) > 0 {
			env = append(env, map[string]any{"name": "VLLM_ADDITIONAL_ARGS", "value": formatVLLMArgs(report.Runtime.Args)})
		}
		names := make([]string, 0, len(report.Runtime.Env))
		for name := range report.Runtime.Env {
			names = append(names, name)
		}
		sort.Strings(names)
		for _, name := range names {
			env = withoutNamed(env, name)
			env = append(env, map[string]any{"name": name, "value": report.Runtime.Env[name]})
		}
		if err := unstructured.SetNestedSlice(container, env, "env"); err != nil {
			return err
		}
		return unstructured.SetNestedSlice(model.Object, containers, "spec", "template", "containers")
	}
	return fmt.Errorf("main container missing from model template")
}
