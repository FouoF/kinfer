# Token Factory

Token Factory 是一个 Kubernetes 模型服务控制台的单节点 PoC。它整合 KServe、vLLM、HAMi、Agentgateway、GuideLLM 和 Prometheus，覆盖模型上线、调用验证、用量查询和基准测试。

模型广场支持 Hugging Face 和 ModelScope。部署时优先选用匹配的 [vLLM Recipes](https://recipes.vllm.ai/) 配方，否则使用 vLLM 默认参数。运行时架构清单由 [提取脚本](tools/extract_vllm_registry.py) 从镜像的 vLLM Model Registry 生成。

## GPU 调度预检

模型部署表单的 TP 默认是「自动」。预检按从小到大的顺序检查 planner 的候选 TP，第一个能调度且通过 Kubernetes 清单校验的配置会回填 TP。手动选定 TP 时，预检只检查这组配置。每个 TP 都重新计算权重、激活与运行时开销，以及一条满上下文请求的 KV cache。共享 GPU 的送检显存至少等于表单中的单卡配额，若需要增加配额，页面会给出提示。提交前需选定具体 TP。

将控制面部署的 `TOKEN_FACTORY_PLANNER_URL` 指向 llm-d-planner，再设置 `TOKEN_FACTORY_GPU_DRY_RUN_URL` 为 RPM 的 HTTPS 完整接口地址，例如 `https://hami-resource-pool-manager.hami-system.svc/dry-run`。如果 RPM 使用私有 CA，将 CA 文件挂载到控制面容器并配置 `TOKEN_FACTORY_GPU_DRY_RUN_CA_FILE`。RPM 使用控制面的 ServiceAccount token，所需的 `model-serving` 命名空间权限为 `resource.hami.io/gpudryruns create`。请求省略 `poolName`，由 RPM 使用现有选池策略。

当前 llm-d-planner 只按 Hugging Face 模型 ID 估算，估算值以 planner 读取到的模型配置为准。ModelScope 部署仍可做 Kubernetes 清单校验。调度结果仅描述查询时单个实例的卡数和每卡显存，副本总容量、算力配额及最终分配由正式调度决定。RPM 返回 503 时重试同一组 TP 一次，接口不可用与明确不可调度分别展示。

测试集群用 `deploy/Dockerfile.llm-d-planner` 构建 `token-factory-planner:transformers-5.27.0`。在新节点部署前，将镜像导入 K3s 的 `k8s.io` containerd 命名空间，或将该镜像发布到节点可访问的镜像仓库并更新 Deployment 的镜像地址。Transformers 5.27.0 可以解析 Qwen4 模型配置。当前 planner 尚未适配 Qwen4 的 MoE TP 规则与混合注意力显存估算，模型的 GPU 调度预检仍不可用。

## 在测试节点安装

```bash
bash deploy/bootstrap-node.sh
export KUBECONFIG="$HOME/.kube/config"
bash deploy/install-core.sh
bash deploy/install-monitoring.sh
kubectl apply -f deploy/manifests/gateway.yaml -f deploy/manifests/epp-tls.yaml
kubectl apply -f deploy/manifests/metrics.yaml -f deploy/manifests/dashboard.json
```

[Helmfile](deploy/helmfile.yaml) 记录独立 Helm Release 和依赖。安装脚本按 Gateway API v1.7.0 → KServe v0.21.0 → GIE v1.6.2 → AgentGateway v1.8.1 的顺序处理 API 和控制器。KServe chart 管理 llm-d 及迁移所需 CRD，GIE 安装步骤更新稳定版 schema。

KServe 管理工作负载、HTTPRoute、InferencePool 和 llm-d EPP。控制面为受管模型生成 `AgentgatewayBackend`，并通过 `LLMInferenceService.spec.router.route.http.spec` 将服务专属的 `/v1/chat/completions` 指向该 Backend。Backend 引用原 InferencePool，EPP 仍以 `FailClose` 选实例。原有调用地址、模型别名和 Key 路径保持稳定，`/v1/models` 和 `/v1/completions` 沿用现有规则。

EPP gRPC 的 TLS 信任设置应用于内部 EPP Service 的 `grpc` 端口，PoC 使用 EPP 自签证书。Agentgateway 从 Chat Completions 响应的 `usage` 读取 Token，Prometheus 以 `agentgateway_gen_ai_client_token_usage_sum` 记录输入和输出。启用网关 Key 策略后可按服务、Key 和流量来源归因。vLLM 运行指标继续由 Prometheus 单独采集。

在单卡上把模型副本缩为 0 并等待旧工作负载退出，再应用 [共享 GPU 补丁](recipes/shared-gpu-patch.json)。两副本各申请 8192 MiB 和 50% GPU 算力。通过 [GuideLLM Job](benchmarks/guidellm.yaml) 运行并发 2、30 秒评测，报告保存在 `benchmark/guidellm-reports` PVC。[成本汇总](benchmarks/cost-summary.jq) 使用物理 GPU 时间和成功输出吞吐计算节点计算成本。

## 本地访问

构建并部署控制台后，可使用下文的端口转发命令。管理接口包含演示会话，适用于隔离的 PoC 环境。

如需从本机验证模型调用，可在网关所在集群执行：

```bash
kubectl -n agentgateway-system port-forward svc/token-factory 18180:80
```

然后在另一个终端运行 `bash tests/inference-smoke.sh "http://127.0.0.1:18180/model-serving/$SERVICE_NAME"`，其中 `SERVICE_NAME` 是已交付的服务名。脚本默认使用 `Qwen/Qwen2.5-0.5B-Instruct` 作为调用模型名，按目标服务的模型别名调整。启用 Key 策略后，可用第二个参数传入包含 `Authorization` 请求头的文件。

## 控制台

[OpenAPI 契约 v1](api/openapi.yaml) 定义模型部署与实例、GPU 资源、Benchmark 和成本接口。Go 后端同时提供同源网页，管理命名空间固定为 `model-serving`。部署清单复用 `benchmark/guidellm-reports`，运行记录保存在 Job 中，报告持久化在 PVC。

在构建机上打包镜像，在目标 K3s 节点导入镜像后部署。

```bash
bash deploy/build-control-plane.sh
docker save token-factory:0.1.14 -o token-factory-0.1.14.tar
```

```bash
sudo k3s ctr images import token-factory-0.1.14.tar
kubectl apply -f deploy/manifests/control-plane.yaml
kubectl -n benchmark port-forward deployment/token-factory 8080:8080
```

打开 [本地控制台](http://localhost:8080)。部署仅在 Pod 回环地址提供管理接口，通过 Kubernetes 的端口转发授权访问。现有手工部署的模型可以查看并评测。控制台创建的模型可以修改运行配置、启停或删除。

可在单节点 PoC 的 Deployment 环境变量中设置 `POC_NODE_HOURLY_USD`。该值在提交 Benchmark 时保存，用于报告里的整机成本折算。集群资产成本使用 OpenCost，物理 GPU 使用 DCGM，分别展示。

### 服务交付与个人 Key

模型广场可浏览 Hugging Face 和 ModelScope 的公开仓库，支持关键词、任务、排序和分页。详情展示上游模型卡片，并将来源、仓库和版本预填到部署表单。Hugging Face 使用详情返回的提交，ModelScope 使用默认分支 `master`。也可以手动填写仓库和版本。预检会拒绝目标运行时没有注册的架构；模型最终是否可调用仍以 vLLM 加载和推理探测为准。新建的自定义模型以服务名作为调用别名，原有服务保留既有 `model` 值。变更 GPU、TP 或模型版本前先停止服务并等待资源释放。服务启动后，后台通过 Agentgateway 发送短文本探测，成功后自动标记为可调用。

诊断保留当前控制面进程最近 512 条试验场和验证请求的状态、耗时与用量，并查询 Kubernetes 事件和所属实例的日志。平台不保存调用文本。按服务、时间、Key 和流量来源查询用量需要启用网关 Key 策略并采集 Agentgateway 指标。请求 ID 诊断仅覆盖经过控制台的请求。ModelScope 使用 KServe 下载镜像作为模型 Pod 的初始化容器。

个人 Key 默认关闭。启用前准备一个无逗号、无空白的随机内部调用凭据，以文件保存，避免在终端输出或命令参数中回显。控制面探测与 GuideLLM Job 从 `benchmark/token-factory-inference` Secret 读取该凭据。Agentgateway 只需要同一凭据的 SHA-256。以下命令在目标集群执行，其中 `TOKEN_FACTORY_KEY_FILE` 指向文件，文件内容为一行凭据且末尾没有换行。

```bash
kubectl -n benchmark create secret generic token-factory-inference --from-file="key=$TOKEN_FACTORY_KEY_FILE"
openssl dgst -sha256 -r "$TOKEN_FACTORY_KEY_FILE" |
  awk '{print $1}' |
  jq -R '{keyHash: ("sha256:" + .), metadata: {internal: true, keyId: "internal"}}' |
  kubectl -n agentgateway-system create configmap token-factory-internal-key --from-file=internal=/dev/stdin
kubectl -n agentgateway-system label configmap token-factory-internal-key token-factory.dynamia.ai/gateway-key=true
kubectl -n benchmark rollout restart deployment/token-factory
kubectl -n benchmark rollout status deployment/token-factory
kubectl apply -f deploy/manifests/gateway-keys.yaml
```

最后一步开始要求调用方提供 Key。API Keys 页按已登录处理，当前会话固定发送 `token-factory-session`，身份是 `token-factory-user`。配置了个人 Key 管理后，仍可用 Kubernetes TokenReview 接受真实用户令牌。用户只能查看或撤销本人签发的 Key。新 Key 可授权多个服务路径。撤销提交后由 Agentgateway 下发，全部副本的实际生效时间仍需在部署环境中验证。
