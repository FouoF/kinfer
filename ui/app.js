const byId = (id) => document.getElementById(id);
const api = "/api/v1";
const pages = ["catalog", "models", "playground", "keys", "usage", "gpus", "benchmarks"];
const sessionToken = "token-factory-session";
const sessionUser = "token-factory-user";
const phaseLabels = {
  Pending: "部署中", Ready: "实例就绪", Delivered: "可调用", CheckFailed: "调用异常", Stopping: "停止中", Inactive: "未运行",
  Deleting: "删除中", Queued: "排队中", Running: "运行中", Succeeded: "已完成", Failed: "失败",
};
const state = { services: [], namespace: null, model: null, trialModel: null,
  run: null, update: 0, editor: null, keysEnabled: false, trialBusy: false };
const number = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 3 });
const money = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 4 });
const dialog = byId("editor");

function escapeHTML(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

function status(element, text, isError = false) {
  element.textContent = text;
  element.hidden = !text;
  element.classList.toggle("error", isError);
}

function schedulingPreview(result, input) {
  if (!result) return "";
  const labels = {
    schedulable: `找到可调度配置 TP=${result.recommendedTP}`,
    unschedulable: input.tensorParallel ? `TP=${input.tensorParallel} 不可调度` : "已检查的 TP 均不可调度",
    unavailable: "暂未得到调度结论",
    not_configured: "调度预检未接入",
  };
  const attempts = result.attempts.map((attempt) => {
    const label = attempt.message || (attempt.schedulable ? "可调度" : "不可调度");
    return `<tr><td>${number.format(attempt.tensorParallel)}</td>
      <td>${display(attempt.estimatedMiB, number, " MiB")}</td>
      <td>${display(attempt.memoryPerGPUMiB, number, " MiB")}</td><td>${escapeHTML(label)}</td></tr>`;
  }).join("");
  const recommendation = result.attempts.find((attempt) => attempt.tensorParallel === result.recommendedTP);
  const adjust = [];
  if (recommendation && input.gpu.mode === "shared" && input.gpu.memoryMiB < recommendation.estimatedMiB) {
    adjust.push(`将每卡显存配额提高到至少 ${number.format(recommendation.estimatedMiB)} MiB`);
  }
  return `<section class="scheduling-preview" aria-label="集群调度预检">
    <h3>${escapeHTML(labels[result.status])}</h3>
    ${result.message ? `<p>${escapeHTML(result.message)}</p>` : ""}
    ${attempts ? `<div class="table-wrap"><table><thead><tr><th>TP</th><th>预估每卡</th><th>送检每卡</th><th>结果</th></tr></thead>
      <tbody>${attempts}</tbody></table></div>
      <p class="hint">按单实例 GPU 数和每卡显存检查，${result.contextTokens ? `估算上下文为 ${number.format(result.contextTokens)} Token。` : ""}只检查单实例的 GPU 和显存，多副本与算力配额由正式调度处理。</p>` : ""}
    ${adjust.length ? `<p>${escapeHTML(adjust.join("，"))}后再提交该配置。</p>` : ""}
    ${result.status === "unavailable" ? `<p class="hint">可以手动填写 TP 和 GPU 配置并提交部署。资源分配以正式调度结果为准。</p>` : ""}
  </section>`;
}

function showPreflight(preview, input) {
  const report = preview.preflight;
  const element = byId("editor-feedback");
  const sourceLabel = {
    "vllm-recipe": "参数来自 vLLM 配方。",
    "vllm-defaults": "没有 vLLM 配方，参数使用 vLLM 默认值。",
  }[report?.parameterSource] || "";
  const findings = (report?.findings || []).map((item) => `<li>${escapeHTML(item.message)}</li>`).join("");
  const args = (report?.runtime?.args || []).map((arg) => escapeHTML(arg)).join(" ");
  let memory = "";
  if (report?.memory?.status === "estimated") {
    const weight = report.memory.modelMemoryGiB ? `权重约 ${number.format(report.memory.modelMemoryGiB)} GiB` : "";
    const kv = report.memory.perTokenKVBytes ? `每 Token KV ${number.format(report.memory.perTokenKVBytes)} 字节` : "";
    memory = `<p>llm-d-planner 估算${[weight, kv].filter(Boolean).join("，")}。</p>`;
  } else if (report?.memory?.message) {
    memory = `<p>${escapeHTML(report.memory.message)}</p>`;
  }
  element.hidden = false;
  element.classList.remove("error");
  const result = preview.tensorParallel
    ? `Kubernetes 清单校验通过。${input.tensorParallel ? "" : `已自动填入 TP=${number.format(preview.tensorParallel)}。`}`
    : "运行时检查已完成。选定 TP 后可校验 Kubernetes 清单。";
  element.innerHTML = `<p>${result}${escapeHTML(sourceLabel)}</p>
    ${report?.runtime?.image ? `<p>运行时镜像 ${escapeHTML(report.runtime.image)}</p>` : ""}
    ${args ? `<p class="hint">${args}</p>` : ""}
    ${findings ? `<ul>${findings}</ul>` : ""}
    ${memory}${schedulingPreview(report?.scheduling, input)}`;
}

function readable(error) {
  return error.code ? `${error.message} (${error.code})` : error.message;
}

async function request(path, { method = "GET", data, headers = {}, signal } = {}) {
  const response = await fetch(path, {
    method,
    signal,
    headers: data === undefined ? headers : { ...headers, "Content-Type": "application/json" },
    body: data === undefined ? undefined : JSON.stringify(data),
    cache: "no-store",
  });
  const body = response.status === 204 ? null : await response.json();
  if (!response.ok) {
    const failure = body?.error ?? { message: `HTTP ${response.status}` };
    const error = new Error(failure.message);
    error.code = failure.code;
    throw error;
  }
  return { body, etag: response.headers.get("ETag") };
}

function collection(name) {
  return `${api}/namespaces/${encodeURIComponent(state.namespace)}/${name}`;
}

function modelPath(name) {
  return `${collection("models")}/${encodeURIComponent(name)}`;
}

function table(headings, rows, empty) {
  if (!rows.length) return `<p class="empty">${escapeHTML(empty)}</p>`;
  return `<table><thead><tr>${headings.map((title) => `<th scope="col">${title}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((row) => `<tr>${row.map((cell) => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

function badge(phase) {
  return `<span class="badge ${escapeHTML(phase)}">${escapeHTML(phaseLabels[phase] ?? phase)}</span>`;
}

function display(value, formatter = number, unit = "") {
  return value == null ? "无数据" : formatter.format(value) + unit;
}

function stat(name, value) {
  return `<div class="stat"><span>${name}</span><strong>${escapeHTML(value)}</strong></div>`;
}

function gpuLabel(gpu) {
  if (gpu?.mode === "full") return "整卡";
  if (gpu?.mode === "shared") return `${gpu.memoryMiB} MiB · ${gpu.coresPercent}%`;
  return "—";
}

function activePage() {
  const page = location.hash.slice(1).split("/")[0];
  return pages.includes(page) ? page : "catalog";
}

function linkedService() {
  return location.hash.slice(1).split("/")[1];
}

function serviceLink(page, name, tab = "") {
  return `#${page}/${encodeURIComponent(name)}${tab ? "/" + tab : ""}`;
}

function availability(model) {
  if (model.delivered) return "Delivered";
  if ((model.phase === "Ready" && model.verification && !model.verification.success) ||
      (model.phase === "Pending" && model.verification?.success)) return "CheckFailed";
  return model.phase;
}

const providerNames = { hf: "Hugging Face", modelscope: "ModelScope" };
const taskNames = {
  "text-generation": "文本生成",
  "image-text-to-text": "图像理解",
  "text-to-image": "图像生成",
  "text-to-image-synthesis": "图像生成",
  "automatic-speech-recognition": "语音识别",
};
const catalogState = {
  provider: "hf", q: "", task: "", sort: "", cursors: [""], page: 0, next: "",
  listKey: "", detail: null, controller: null,
};

function catalogTasks(tasks = []) {
  return tasks.slice(0, 4).map((task) => `<span class="catalog-tag">${escapeHTML(taskNames[task] ?? task)}</span>`).join("");
}

function catalogListItem(provider, item) {
  const link = `#catalog/${provider}/${encodeURIComponent(item.id)}`;
  return `<article class="panel catalog-card">
    <header><h2><a href="${link}">${escapeHTML(item.name || item.id)}</a></h2>
      ${item.name && item.name !== item.id ? `<p class="catalog-id">${escapeHTML(item.id)}</p>` : ""}</header>
    <div class="catalog-tags">${catalogTasks(item.tasks)}
      ${item.gated ? '<span class="catalog-tag">需申请访问</span>' : ""}</div>
    ${item.description ? `<p class="catalog-description">${escapeHTML(item.description)}</p>` : ""}
    <div class="catalog-meta">
      ${item.downloads == null ? "" : `<span>下载 ${number.format(item.downloads)}</span>`}
      ${item.likes == null ? "" : `<span>赞 ${number.format(item.likes)}</span>`}
      ${item.license ? `<span>${escapeHTML(item.license)}</span>` : ""}
    </div>
  </article>`;
}

function catalogDetailView(provider, item) {
  const cardTexts = { missing: "该仓库暂无模型卡片。", restricted: "模型卡片需要在来源平台取得访问权限。" };
  const updated = item.updatedAt ? new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium" }).format(new Date(item.updatedAt)) : "";
  return `<a class="catalog-back" href="#catalog">← 返回模型广场</a>
    <header class="heading catalog-detail-heading"><div>
      <p class="catalog-id">${escapeHTML(providerNames[provider])}</p>
      <h1>${escapeHTML(item.name || item.id)}</h1>
      ${item.name && item.name !== item.id ? `<p class="catalog-id">${escapeHTML(item.id)}</p>` : ""}
    </div><div class="catalog-actions">
      <a href="${escapeHTML(item.sourceUrl)}" target="_blank" rel="noopener noreferrer">查看源仓库 ↗</a>
      ${item.deployable ? '<button class="primary" type="button" data-catalog-deploy>配置部署</button>' : ""}
    </div></header>
    <section class="panel catalog-facts">
      <div class="catalog-tags">${catalogTasks(item.tasks)}${item.gated ? '<span class="catalog-tag">需申请访问</span>' : ""}</div>
      ${item.description ? `<p>${escapeHTML(item.description)}</p>` : ""}
      <dl>
        ${item.license ? `<dt>许可证</dt><dd>${escapeHTML(item.license)}</dd>` : ""}
        ${item.revision ? `<dt>版本</dt><dd><code>${escapeHTML(item.revision)}</code></dd>` : ""}
        ${updated ? `<dt>最近更新</dt><dd>${escapeHTML(updated)}</dd>` : ""}
        ${item.downloads == null ? "" : `<dt>下载</dt><dd>${number.format(item.downloads)}</dd>`}
      </dl>
      ${item.deployable ? '<p class="hint">提交前会按 vLLM 配方和运行时注册表做预检。能否跑通仍以加载和调用结果为准。</p>' : ""}
    </section>
    <article class="panel model-card"><h2>模型卡片</h2>
      ${item.cardStatus === "available" ? `<div class="model-card-body">${item.cardHtml}</div>` :
        `<p class="empty">${escapeHTML(cardTexts[item.cardStatus])}</p>`}
    </article>`;
}

async function catalog(revision, manual) {
  const [, provider, encoded] = location.hash.slice(1).split("/");
  const detail = byId("catalog-detail");
  detail.hidden = !provider;
  byId("catalog-overview").hidden = Boolean(provider);
  catalogState.controller?.abort();
  const controller = new AbortController();
  catalogState.controller = controller;
  if (provider) {
    window.scrollTo(0, 0);
    catalogState.detail = null;
    detail.innerHTML = '<a class="catalog-back" href="#catalog">← 返回模型广场</a><p class="empty" role="status">正在读取模型详情…</p>';
    if (!Object.hasOwn(providerNames, provider) || !encoded) throw new Error("模型地址无效。");
    const params = new URLSearchParams({ repo: decodeURIComponent(encoded) });
    const { body } = await request(`${api}/catalog/${provider}/model?${params}`, { signal: controller.signal });
    if (revision !== state.update) return;
    catalogState.detail = { provider, item: body };
    detail.innerHTML = catalogDetailView(provider, body);
    return;
  }
  const { provider: source, q, task, sort, page, cursors } = catalogState;
  const upstreamTask = source === "modelscope" && task === "text-to-image" ? "text-to-image-synthesis" : task;
  const params = new URLSearchParams({ q, task: upstreamTask, sort, cursor: cursors[page] });
  const path = `${api}/catalog/${source}/models?${params}`;
  if (!manual && catalogState.listKey === path) return;
  catalogState.listKey = "";
  byId("catalog-list").replaceChildren();
  byId("catalog-pages").hidden = true;
  status(byId("catalog-status"), `正在读取 ${providerNames[source]} 的模型…`);
  const { body } = await request(path, { signal: controller.signal });
  if (revision !== state.update) return;
  catalogState.listKey = path;
  catalogState.next = body.nextCursor ?? "";
  status(byId("catalog-status"), body.items.length ? "" : "没有符合筛选条件的模型。");
  byId("catalog-list").innerHTML = body.items.map((item) => catalogListItem(source, item)).join("");
  byId("catalog-pages").hidden = !page && !catalogState.next;
  byId("catalog-page").textContent = `第 ${page + 1} 页`;
  byId("catalog-prev").disabled = !page;
  byId("catalog-next").disabled = !catalogState.next;
}

function searchCatalog() {
  const filters = new FormData(byId("catalog-filters"));
  for (const field of ["provider", "q", "task", "sort"]) catalogState[field] = filters.get(field).trim();
  catalogState.page = 0;
  catalogState.cursors = [""];
  void refresh({ manual: true });
}

async function loadServices(revision) {
  const { body } = await request(collection("models"));
  if (revision !== state.update) return false;
  state.services = body.items;
  return true;
}

function populateServices(id, items) {
  const selector = byId(id);
  const selected = items.find((item) => encodeURIComponent(item.name) === linkedService())?.name ?? selector.value;
  selector.replaceChildren(...items.map((item) => new Option(item.name, item.name)));
  if (items.some((item) => item.name === selected)) selector.value = selected;
  selector.disabled = !items.length;
  return items.find((item) => item.name === selector.value);
}

function accessCommand(model, stream, prompt) {
  const quote = (value) => "'" + value.replaceAll("'", "'\"'\"'") + "'";
  const body = { model: model.servedModel, messages: [{ role: "user", content: prompt }], stream };
  const authHeader = state.keysEnabled ? ` -H "Authorization: Bearer $TOKEN_FACTORY_API_KEY"` : "";
  return `curl ${stream ? "--no-buffer " : ""}--fail-with-body ${quote(model.baseURL + "/v1/chat/completions")} \\\n  -H 'Content-Type: application/json'${authHeader} \\\n  --data ${quote(JSON.stringify(body))}`;
}

function commandBlock(command) {
  return `<pre><code>${escapeHTML(command)}</code></pre><button type="button" data-copy>复制命令</button>`;
}

async function renderPlayground(revision) {
  if (!await loadServices(revision)) return;
  const model = populateServices("trial-service", state.services.filter((item) => item.delivered && item.baseURL && item.servedModel));
  if (state.trialModel !== model?.name) {
    byId("trial-result").hidden = true;
    state.trialModel = model?.name;
  }
  byId("trial-form").querySelectorAll("button").forEach((button) => { button.disabled = !model || state.trialBusy; });
}

async function renderUsage(revision) {
  if (!await loadServices(revision)) return;
  const service = populateServices("usage-service", state.services);
  const result = byId("usage-result");
  if (!service) {
    result.innerHTML = '<p class="empty">暂无服务可查询。</p>';
    return;
  }
  result.innerHTML = '<p class="empty">正在读取用量…</p>';
  const span = byId("usage-window").value;
  const source = byId("usage-source").value;
  const keyId = byId("usage-key").value.trim();
  const params = new URLSearchParams({ window: span, source });
  if (keyId) params.set("keyId", keyId);
  const path = modelPath(service.name);
  const [{ body }, { body: usage }] = await Promise.all([
    request(`${path}/metrics?window=${span}`),
    request(`${path}/usage?${params}`),
  ]);
  if (revision !== state.update) return;
  result.innerHTML = `<div class="stats">
    ${stat("请求数", display(usage.requests))}${stat("HTTP 错误", display(usage.errors))}
    ${stat("输入 Token", display(usage.inputTokens))}${stat("输出 Token", display(usage.outputTokens))}
    </div><div class="panel"><h2>服务运行指标</h2><div class="stats">
    ${stat("输出吞吐", display(body.outputTokensPerSecond, number, " token/s"))}
    ${stat("TTFT p95", display(body.ttftP95Ms, number, " ms"))}</div>
    <p class="hint">运行指标覆盖服务的全部流量。网关用量须启用 Key 策略并采集指标，未采集时显示无数据。</p>
    <p class="hint"><a href="${serviceLink("models", service.name, "diagnostics")}">查看服务诊断</a></p></div>`;
}

async function renderModels(revision) {
  if (!await loadServices(revision)) return;
  state.model = state.services.find((item) => encodeURIComponent(item.name) === linkedService())?.name ?? null;
  byId("model-list").innerHTML = table(
    ["模型服务", "运行状态", "就绪 / 期望", "GPU / 实例", "管理方式"],
    state.services.map((m) => [
      `<a href="${serviceLink("models", m.name)}">${escapeHTML(m.name)}</a>`,
      badge(availability(m)), `${m.readyReplicas} / ${m.desiredReplicas}`, escapeHTML(gpuLabel(m.gpu)),
      m.managed ? "控制台" : "外部部署",
    ]), "还没有模型服务。",
  );
  if (state.model) {
    await renderDetail(state.model, revision);
  } else {
    state.model = null;
    byId("model-detail").hidden = true;
  }
}

async function renderDetail(name, revision) {
  const path = modelPath(name);
  const [{ body: model }, { body: instances }, metrics] = await Promise.all([
    request(path), request(`${path}/instances`),
    request(`${path}/metrics?window=15m`).catch((error) => ({ error })),
  ]);
  if (revision !== state.update) return;
  const tab = location.hash.slice(1).split("/")[2] ?? "overview";
  const tabs = [["overview", "概览"], ["access", "接入"], ["diagnostics", "诊断"]];
  const actions = [
    model.phase === "Ready" ? '<button data-action="benchmark">运行 Benchmark</button>' : "",
    model.managed && model.phase !== "Deleting" ? `<button data-action="change">调整配置</button><button data-action="${model.phase === "Inactive" ? "start" : "stop"}" ${model.phase === "Stopping" ? "disabled" : ""}>${model.phase === "Inactive" ? "启动服务" : "停止服务"}</button><button class="danger" data-action="delete">${model.phase === "Pending" ? "取消部署" : "删除"}</button>` : "",
  ].join("");
  const conditions = model.conditions.filter((c) => c.reason || c.message);
  const detail = byId("model-detail");
  detail.hidden = false;
  const instanceTable = `<div class="table-wrap">${table(["Pod", "节点", "阶段", "诊断"],
    instances.items.map((p) => [
      escapeHTML(p.name), escapeHTML(p.node || "—"),
      p.ready ? "实例就绪" : !p.node ? "等待资源" : escapeHTML(p.phase === "Pending" ? "准备模型 / 启动中" : p.phase || "等待状态"),
      escapeHTML([p.reason, p.message].filter(Boolean).join(" · ") || "—"),
    ]), "暂无推理副本。")}</div>`;
  const metricPanel = `
    <h3>最近 15 分钟 · Prometheus</h3>
    ${metrics.error ? `<p>${escapeHTML(readable(metrics.error))}</p>` : `<div class="stats">
      ${stat("输出吞吐", display(metrics.body.outputTokensPerSecond, number, " token/s"))}
      ${stat("TTFT p95", display(metrics.body.ttftP95Ms, number, " ms"))}</div>`}`;
  const overview = `<ol class="steps"><li class="completed">已提交</li>
    <li class="${model.phase === "Ready" ? "completed" : ""}">实例就绪</li>
    <li class="${model.verification?.success ? "completed" : ""}">${model.verification ? model.verification.success ? "验证调用通过" : "验证调用失败" : "等待验证调用"}</li>
    <li class="${model.delivered ? "completed" : ""}">${model.delivered ? "已自动交付" : "等待交付"}</li></ol>
    ${model.phase === "Ready" ? `<div class="line-items"><button type="button" data-action="verify">重新验证</button><small>${escapeHTML(model.verification?.error || model.verification?.requestId || "")}</small></div>` : ""}
    <dl><dt>实际模型</dt><dd><code>${escapeHTML(model.servedModel || "—")}</code></dd>
    <dt>配置版本</dt><dd>${model.generation}</dd>${model.recipe ? `<dt>配方版本</dt><dd>${escapeHTML(model.recipe.version)}</dd>` : ""}
    <dt>实例</dt><dd>${model.readyReplicas} / ${model.desiredReplicas}</dd>
    <dt>每实例 GPU</dt><dd>${escapeHTML(gpuLabel(model.gpu))}</dd></dl>
    ${model.resourcesReleased ? '<p class="hint">旧实例已退出，资源已释放。</p>' : ""}
    ${model.source?.revision ? `<p class="hint">模型来源版本 ${escapeHTML(model.source.revision)}</p>` : ""}
    <h3>实例</h3>${instanceTable}`;
  const access = model.baseURL && model.servedModel ? `<dl>
    <dt>调用地址</dt><dd class="line-items"><code>${escapeHTML(model.baseURL + "/v1")}</code><button type="button" data-copy>复制地址</button></dd>
    <dt>请求 model</dt><dd class="line-items"><code>${escapeHTML(model.servedModel)}</code><button type="button" data-copy>复制模型名</button></dd></dl>
    <p class="hint">当前地址是集群内入口。调用模型名在服务变更时保持稳定。</p>
    <div class="line-items"><a href="${serviceLink("playground", model.name)}">去试验场</a><a href="#keys">管理个人 Key</a></div>
    <h3>普通调用</h3><div>${commandBlock(accessCommand(model, false, "你好"))}</div>
    <h3>流式调用</h3><div>${commandBlock(accessCommand(model, true, "你好"))}</div>` :
    '<p class="hint">等待服务提供调用地址。</p>';
  const diagnosis = `<h3>请求诊断</h3><form id="request-search" class="filters">
    <label class="inline">请求 ID <input name="requestId" placeholder="所有请求"></label>
    <label class="inline">时间窗 <select name="window"><option>15m</option><option>1h</option><option>6h</option><option>24h</option></select></label>
    <button type="submit">查找</button></form><div id="request-results"></div>
    <p class="hint">请求记录来自控制台探测和试验场。下方控制器条件和实例状态供同一时段排查。</p>
    <h3>控制器条件</h3><div class="table-wrap">${table(["条件", "状态", "原因"],
      conditions.map((c) => [escapeHTML(c.type), escapeHTML(c.status), escapeHTML([c.reason, c.message].filter(Boolean).join(" · "))]),
      "暂无控制器诊断。")}</div><h3>实例</h3>${instanceTable}
    <form id="instance-logs" class="filters">
      <label class="inline">Pod <select name="pod" ${instances.items.length ? "" : "disabled"}>
        ${instances.items.map((p) => `<option>${escapeHTML(p.name)}</option>`).join("")}
      </select></label>
      <label class="inline">容器 <select name="container"><option value="main">vLLM</option>
        <option value="storage-initializer">HF 下载</option><option value="token-factory-download">ModelScope 下载</option></select></label>
      <button type="submit" ${instances.items.length ? "" : "disabled"}>查看日志</button></form>
    <div id="instance-log-output"></div>${metricPanel}`;
  detail.innerHTML = `<article class="detail">
    <header class="detail-head"><div class="line-items"><h2>${escapeHTML(model.name)}</h2>${badge(availability(model))}</div><div class="actions">${actions}</div></header>
    <nav class="detail-nav" aria-label="服务详情">${tabs.map(([key, label]) =>
      `<a href="${serviceLink("models", model.name, key)}" ${tab === key ? 'aria-current="page"' : ""}>${label}</a>`).join("")}</nav>
    ${({ access, diagnostics: diagnosis })[tab] ?? overview}
  </article>`;
  if (tab === "diagnostics") await renderRequests(name, new URLSearchParams({ window: "15m" }));
}

async function renderRequests(name, params) {
  const target = byId("request-results");
  try {
    const { body } = await request(`${modelPath(name)}/diagnostics?${params}`);
    target.innerHTML = `<div class="table-wrap">${table(["请求 ID","来源","时间","HTTP","耗时","结果"], body.items.map((item) => [
      escapeHTML(item.requestId), item.source === "probe" ? "探测" : "试验场",
      escapeHTML(new Date(item.time).toLocaleString("zh-CN")), escapeHTML(item.httpStatus ?? "—"),
      escapeHTML(item.durationMs + " ms"), escapeHTML(item.error || "成功"),
    ]), "该时间窗内未找到控制台请求。")}</div>
    <h3>同一时段的事件</h3><div class="table-wrap">${table(["时间","对象","原因"], body.events.map((e) => [
      escapeHTML(new Date(e.time).toLocaleString("zh-CN")), escapeHTML(e.object), escapeHTML([e.reason,e.message].filter(Boolean).join(" · ")),
    ]), "该时间窗内无关联资源事件。")}</div>`;
  } catch (error) {
    target.textContent = readable(error);
  }
}

async function renderGPUs(revision) {
  const span = byId("cost-window").value;
  const [gpu, costs] = await Promise.allSettled([request(`${api}/gpus`), request(`${api}/costs?window=${span}`)]);
  if (revision !== state.update) return;
  byId("cost-summary").innerHTML = `${stat("物理 GPU · DCGM", gpu.status === "fulfilled" ? display(gpu.value.body.physicalCount) : "查询失败")}
    ${stat(`资产成本 · OpenCost · ${span}`, costs.status === "fulfilled" ? display(costs.value.body.clusterAssetCostUSD, money) : "查询失败")}`;
  byId("gpu-list").innerHTML = gpu.status === "fulfilled"
    ? table(["节点", "HAMi 逻辑槽位", "申请整卡", "申请显存", "申请算力"], gpu.value.body.items.map((n) => [
      escapeHTML(n.name), number.format(n.logicalSlots), number.format(n.requestedFull),
      display(n.requestedMemoryMiB, number, " MiB"), display(n.requestedCoresPercent, number, "%"),
    ]), "没有 GPU 节点。")
    : `<p class="empty">${escapeHTML(readable(gpu.reason))}</p>`;
  if (costs.status === "rejected") status(byId("notice"), readable(costs.reason), true);
}

async function renderBenchmarks(revision) {
  const { body } = await request(collection("benchmarks"));
  if (revision !== state.update) return;
  byId("benchmark-list").innerHTML = table(["运行", "模型", "状态", "并发 / 时长", "提交时间"], body.items.map((b) => [
    `<button class="text" data-run="${escapeHTML(b.id)}">${escapeHTML(b.id)}</button>`,
    escapeHTML(b.modelName), badge(b.phase), `${b.parameters.concurrency} / ${b.parameters.durationSeconds}s`,
    escapeHTML(new Date(b.createdAt).toLocaleString("zh-CN")),
  ]), "暂无运行记录。打开就绪的模型服务即可提交 Benchmark。");
  if (state.run && body.items.some((b) => b.id === state.run)) {
    await renderRun(state.run, revision);
  } else {
    state.run = null;
    byId("report").hidden = true;
  }
}

async function renderRun(id, revision) {
  const path = `${collection("benchmarks")}/${encodeURIComponent(id)}`;
  const { body: run } = await request(path);
  const report = run.phase === "Succeeded" ? await request(`${path}/report`).catch((error) => ({ error })) : null;
  if (revision !== state.update) return;
  let content = `<p>${escapeHTML(run.message || run.reason || phaseLabels[run.phase])}</p>`;
  if (report?.error) content = `<p>${escapeHTML(readable(report.error))}</p>`;
  if (report?.body) {
    const { summary, cost, attribution } = report.body;
    content = `<div class="stats">
      ${stat("输出吞吐", display(summary.outputTokensPerSecond, number, " token/s"))}
      ${stat("TTFT p95", display(summary.ttftP95Ms, number, " ms"))}
      ${stat("TPOT p95", display(summary.tpotP95Ms, number, " ms"))}
      ${stat("整机估算 USD / 百万输出 token", display(cost?.usdPerMillionOutputTokens, money))}
      </div><dl>
      <dt>成功 / 错误 / 未完成请求</dt><dd>${summary.successfulRequests} / ${summary.erroredRequests} / ${summary.incompleteRequests}</dd>
      <dt>成功输出 token</dt><dd>${number.format(summary.outputTokens)}</dd>
      <dt>配置归属</dt><dd>${attribution === "generationUnchangedAtRead" ? "读取时配置版本与提交时一致" : "无法确认结果对应单一配置版本"}</dd>
      ${run.configuration ? `<dt>提交时配置</dt><dd>${escapeHTML(run.configuration.source?.revision ?? run.recipe?.version ?? "—")} · ${run.configuration.replicas} 实例 · TP ${run.configuration.tensorParallel} · ${escapeHTML(gpuLabel(run.configuration.gpu))}</dd>` : ""}
      <dt>提交时负载</dt><dd>并发 ${run.parameters.concurrency} · ${run.parameters.durationSeconds}s · 输入 ${run.parameters.promptTokens} / 输出 ${run.parameters.outputTokens} token</dd>
      <dt>原始数据</dt><dd><a href="${path}/report">JSON 报告</a></dd>
      </dl>`;
  }
  const element = byId("report");
  element.hidden = false;
  element.innerHTML = `<article class="detail"><header class="detail-head"><h2>${escapeHTML(id)}</h2>${badge(run.phase)}</header>
    <p>${escapeHTML(run.modelName)} · 配置版本 ${run.modelGeneration}</p><h3>运行结果</h3>${content}</article>`;
}

async function refresh({ manual = false } = {}) {
  const revision = ++state.update;
  const page = activePage();
  for (const name of pages) {
    byId(name).hidden = name !== page;
    const link = document.querySelector(`nav a[href="#${name}"]`);
    if (name === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (manual || page === "catalog") status(byId("notice"), "");
  if (page !== "catalog") catalogState.controller?.abort();
  try {
    if (!state.namespace) {
      const { body } = await request(`${api}/recipes`);
      if (revision !== state.update) return;
      state.namespace = body.namespace;
      state.keysEnabled = body.keysEnabled;
      byId("namespace").textContent = body.namespace;
      byId("open-create").disabled = false;
      byId("open-source").disabled = false;
    }
    await { catalog, models: renderModels, playground: renderPlayground, keys: renderKeys,
      usage: renderUsage, gpus: renderGPUs, benchmarks: renderBenchmarks }[page](revision, manual);
  } catch (error) {
    if (revision === state.update) {
      if (page === "usage") byId("usage-result").textContent = "";
      if (page === "catalog") {
        status(byId("catalog-status"), "");
        if (!byId("catalog-detail").hidden) {
          byId("catalog-detail").innerHTML = '<a class="catalog-back" href="#catalog">← 返回模型广场</a>';
        }
      }
      status(byId("notice"), readable(error), true);
    }
  }
}

function field(label, name, value, min, max) {
  return `<label>${label}<input name="${name}" type="number" min="${min}" max="${max}" value="${escapeHTML(value)}" required></label>`;
}

function gpuFields(gpu) {
  return `<label>GPU 模式<select name="mode">
    <option value="full">整卡</option><option value="shared" ${gpu?.mode === "shared" ? "selected" : ""}>共享卡</option>
    </select></label><div id="shared" ${gpu?.mode !== "shared" ? "hidden" : ""}>
      ${field("显存 MiB", "memoryMiB", gpu?.memoryMiB ?? 8192, 1024, 23040)}
      ${field("算力配额 %", "coresPercent", gpu?.coresPercent ?? 50, 1, 100)}
    </div>`;
}

function openEditor(kind, model = null, etag = null, catalogSource = null) {
  const titles = { source: "部署公开模型", change: "保存配置", start: "启动服务", stop: "停止服务", benchmark: "运行 Benchmark",
    delete: model?.phase === "Pending" ? "取消部署" : "删除模型服务" };
  state.editor = { kind, model, etag, benchmarkKey: null, benchmarkBody: null };
  byId("editor-title").textContent = titles[kind];
  byId("submit").textContent = titles[kind];
  byId("submit").classList.toggle("danger", kind === "delete");
  byId("preview").hidden = kind !== "source";
  status(byId("editor-feedback"), "");
  const editor = byId("editor-fields");
  switch (kind) {
    case "source":
      editor.innerHTML = `<label>部署名称<input name="name" maxlength="40" pattern="[a-z0-9]([a-z0-9\\-]{0,38}[a-z0-9])?" required autofocus></label>
        <label>模型来源<select name="provider"><option value="hf">Hugging Face</option><option value="modelscope" ${catalogSource?.provider === "modelscope" ? "selected" : ""}>ModelScope</option></select></label>
        <label>模型仓库<input name="repository" value="${escapeHTML(catalogSource?.repo ?? "")}" placeholder="owner/model" required></label>
        <label>模型版本<input name="revision" value="${escapeHTML(catalogSource?.revision ?? "")}" placeholder="commit、tag 或分支" required></label>
        ${field("实例数", "replicas", 1, 1, 10)}
        <label>每实例单节点 TP<select name="tp"><option value="">自动</option>
          ${Array.from({ length: 16 }, (_, i) => `<option>${i + 1}</option>`).join("")}</select></label>
        ${gpuFields({ mode: "full" })}<div class="resource-summary" id="resource-summary" aria-live="polite"></div>`;
      break;
    case "change":
      editor.innerHTML = `<p>当前配置 · ${model.desiredReplicas} 个实例 · ${escapeHTML(gpuLabel(model.gpu))}</p>
        ${field("实例数", "replicas", Math.max(1, model.configuredReplicas ?? model.desiredReplicas), 1, 10)}
        ${field("每实例单节点 TP", "tp", model.tensorParallel, 1, 16)}
        ${model.source ? `<label>模型版本<input name="revision" value="${escapeHTML(model.source.revision)}" required></label>` : ""}
        ${gpuFields(model.gpu)}<div class="resource-summary" id="resource-summary" aria-live="polite"></div>
        <p class="hint">调整实例数可能影响当前容量。更改 GPU、TP 或模型版本前，先停止服务并等待资源释放。</p>`;
      break;
    case "benchmark":
      editor.innerHTML = `${field("并发数", "concurrency", 2, 1, 32)}
        ${field("持续秒数", "durationSeconds", 30, 5, 300)}
        ${field("输入 token", "promptTokens", 64, 1, 1024)}
        ${field("输出 token", "outputTokens", 32, 1, 512)}`;
      break;
    case "stop":
    case "start":
      editor.innerHTML = kind === "stop" ? '<p>停止后调用会中断，实例退出后释放 GPU。</p>' :
        '<p>启动后会重新准备模型。就绪后探测一次，成功即可调用；失败则约 30 秒后重试。</p>';
      break;
    case "delete":
      editor.innerHTML = `<p>${model.phase === "Pending" ? "取消并删除部署" : "删除"} <strong>${escapeHTML(model.name)}</strong> 及它管理的推理资源？</p>
        <p class="hint">删除会停止该服务的调用。提交后会在服务列表追踪删除状态。</p>`;
      break;
  }
  syncGPUFields();
  renderResourceSummary();
  dialog.showModal();
}

function syncGPUFields() {
  const shared = byId("shared");
  if (!shared) return;
  shared.hidden = byId("editor-form").elements.mode.value !== "shared";
  for (const input of shared.querySelectorAll("input")) input.disabled = shared.hidden;
}

function renderResourceSummary() {
  const summary = byId("resource-summary");
  if (!summary) return;
  const fields = byId("editor-form").elements;
  const instances = fields.replicas.valueAsNumber;
  const tp = Number(fields.tp.value);
  const memory = fields.memoryMiB.valueAsNumber;
  const cores = fields.coresPercent.valueAsNumber;
  const shared = fields.mode.value === "shared";
  if (!tp && state.editor.kind === "source") {
    summary.textContent = "预检或手动选择 TP 后显示资源申请量。";
    return;
  }
  if (![fields.replicas, fields.tp, fields.memoryMiB, fields.coresPercent].every((input) => input.checkValidity())) {
    summary.textContent = "填写有效资源参数后显示申请量。";
    return;
  }
  const unit = shared ? `${number.format(memory)} MiB · ${cores}% 算力配额` : `${number.format(tp)} 张整卡`;
  const total = shared ? `${number.format(memory * instances * tp)} MiB · ${number.format(cores * instances * tp)}% 算力配额` :
    `${number.format(instances * tp)} 张整卡`;
  const current = state.editor.model;
  const countChange = current ? instances - current.desiredReplicas : 0;
  summary.innerHTML = `<dl><dt>每实例</dt><dd>${shared && tp > 1 ? `${tp} 份 × ` : ""}${unit}</dd>
    <dt>总申请</dt><dd>${total}</dd>
    ${current ? `<dt>实例变化</dt><dd>${countChange > 0 ? "+" : ""}${countChange}</dd>` : ""}</dl>
    ${tp > 1 ? '<p class="hint">每个实例的 TP 资源必须由同一节点满足。</p>' : ""}
    ${tp > 1 && shared ? '<p class="hint">TP 与共享 GPU 的组合仍待验证。</p>' : ""}`;
}

function editorPayload() {
  const { kind, model } = state.editor;
  const form = new FormData(byId("editor-form"));
  if (kind === "benchmark") return Object.fromEntries(Array.from(form, ([name, value]) => [name, Number(value)]));
  if (kind === "delete") return undefined;
  if (kind === "start" || kind === "stop") return { action: kind };
  const gpu = { mode: form.get("mode") };
  if (gpu.mode === "shared") {
    gpu.memoryMiB = Number(form.get("memoryMiB"));
    gpu.coresPercent = Number(form.get("coresPercent"));
  }
  const tp = Number(form.get("tp"));
  const spec = { replicas: Number(form.get("replicas")), ...(tp ? { tensorParallel: tp } : {}), gpu };
  if (kind === "change") return model.source && form.get("revision") !== model.source.revision ? { ...spec, source: { ...model.source, revision: form.get("revision") } } : spec;
  return { ...spec, name: form.get("name"), source: { provider: form.get("provider"), model: form.get("repository").trim(), revision: form.get("revision").trim() } };
}

async function submitEditor(preview) {
  const form = byId("editor-form");
  if (!form.reportValidity()) return;
  const current = state.editor;
  const { kind, model, etag } = current;
  const data = editorPayload();
  if (!preview && kind === "source" && !data.tensorParallel) {
    status(byId("editor-feedback"), "请先运行预检获取 TP，或手动选择 TP 后再提交。", true);
    return;
  }
  for (const element of [byId("submit"), byId("preview"), byId("close-editor")]) element.disabled = true;
  status(byId("editor-feedback"), "");
  try {
    if (preview) {
      status(byId("editor-feedback"), "正在检查运行时和集群资源…");
      const { body } = await request(`${collection("models")}/preview`, { method: "POST", data });
      if (state.editor === current && JSON.stringify(editorPayload()) === JSON.stringify(data)) {
        if (!data.tensorParallel && body.tensorParallel) {
          form.elements.tp.value = String(body.tensorParallel);
          renderResourceSummary();
        }
        showPreflight(body, data);
      }
      return;
    }
    let message;
    if (kind === "source") {
      const { body } = await request(collection("models"), { method: "POST", data });
      state.model = body.name;
      location.hash = serviceLink("models", body.name);
      message = `已提交 ${body.name}。`;
    } else if (kind === "benchmark") {
      const serialized = JSON.stringify(data);
      if (current.benchmarkBody !== serialized) {
        current.benchmarkKey = crypto.randomUUID();
        current.benchmarkBody = serialized;
      }
      const { body } = await request(`${modelPath(model.name)}/benchmarks`, {
        method: "POST", data, headers: { "Idempotency-Key": current.benchmarkKey },
      });
      state.run = body.id;
      location.hash = "benchmarks";
      message = "已提交 Benchmark。";
    } else if (kind === "change" || kind === "stop" || kind === "start") {
      const power = kind !== "change";
      await request(modelPath(model.name) + (power ? "/power" : ""), {
        method: power ? "POST" : "PUT", data, headers: { "If-Match": etag },
      });
      message = kind === "change" ? "已保存配置。" : kind === "start" ? "已提交启动。" : "已提交停止。";
    } else {
      await request(modelPath(model.name), { method: "DELETE", headers: { "If-Match": etag } });
      message = model.phase === "Pending" ? "已提交取消部署。" : "已提交删除。";
    }
    dialog.close();
    status(byId("notice"), message);
    await refresh();
  } catch (error) {
    const suffix = error.code === "PRECONDITION_FAILED" ? "。关闭此窗口后重新打开操作。" : "";
    status(byId("editor-feedback"), readable(error) + suffix, true);
  } finally {
    for (const element of [byId("submit"), byId("preview"), byId("close-editor")]) element.disabled = false;
  }
}

byId("open-create").addEventListener("click", () => openEditor("source"));
byId("open-source").addEventListener("click", () => openEditor("source"));
byId("catalog-filters").addEventListener("submit", (event) => {
  event.preventDefault();
  searchCatalog();
});
byId("catalog-filters").addEventListener("change", (event) => {
  if (event.target.tagName === "SELECT") searchCatalog();
});
byId("catalog-prev").addEventListener("click", () => {
  if (catalogState.page <= 0) return;
  catalogState.page--;
  void refresh();
});
byId("catalog-next").addEventListener("click", () => {
  if (!catalogState.next) return;
  catalogState.page++;
  catalogState.cursors[catalogState.page] = catalogState.next;
  void refresh();
});
byId("catalog-detail").addEventListener("click", (event) => {
  const selected = catalogState.detail;
  if (!selected) return;
  if (event.target.closest("[data-catalog-deploy]")) {
    openEditor("source", null, null, { provider: selected.provider, repo: selected.item.id, revision: selected.item.revision });
  }
  const anchor = event.target.closest(".model-card-body a[href^='#']");
  if (anchor) {
    event.preventDefault();
    const target = document.getElementById(anchor.hash.slice(1));
    if (target?.closest(".model-card-body")) target.scrollIntoView();
  }
});
byId("close-editor").addEventListener("click", () => dialog.close());
dialog.addEventListener("cancel", (event) => { if (byId("submit").disabled) event.preventDefault(); });
byId("editor-form").addEventListener("change", (event) => { if (event.target.name === "mode") syncGPUFields(); });
byId("editor-form").addEventListener("input", (event) => {
  if (event.target.name === "mode") syncGPUFields();
  renderResourceSummary();
  status(byId("editor-feedback"), "");
});
byId("editor-form").addEventListener("submit", (event) => { event.preventDefault(); void submitEditor(false); });
byId("preview").addEventListener("click", () => void submitEditor(true));
byId("refresh").addEventListener("click", () => void refresh({ manual: true }));
byId("cost-window").addEventListener("change", () => void refresh({ manual: true }));
byId("usage-key").addEventListener("change", () => void refresh({ manual: true }));
byId("usage-source").addEventListener("change", () => void refresh({ manual: true }));
byId("usage-window").addEventListener("change", () => void refresh({ manual: true }));
for (const [id, page] of [["usage-service", "usage"], ["trial-service", "playground"]]) {
  byId(id).addEventListener("change", (event) => {
    if (page === "playground") byId("trial-result").hidden = true;
    location.hash = serviceLink(page, event.target.value);
  });
}
byId("trial-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const model = state.services.find((item) => item.name === byId("trial-service").value);
  const prompt = byId("trial-input").value;
  if (!model?.baseURL || !prompt.trim() || state.trialBusy) return;
  const stream = byId("trial-stream").checked;
  const result = byId("trial-result");
  const output = document.createElement("pre");
  result.replaceChildren(output);
  result.hidden = false;
  state.trialBusy = true;
  byId("trial-form").querySelectorAll("button").forEach((button) => { button.disabled = true; });
  status(byId("trial-status"), "正在调用…");
  let requestId;
  try {
    const response = await fetch(`${modelPath(model.name)}/playground`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({text: prompt, stream}),
    });
    requestId = response.headers.get("X-Request-ID");
    if (!response.ok) throw new Error((await response.json()).error?.message ?? `HTTP ${response.status}`);
    if (stream) await displayStream(response, output);
    else output.textContent = (await response.json()).choices[0].message.content;
    status(byId("trial-status"), requestId ? `请求 ID ${requestId}` : "调用完成。");
  } catch (error) {
    status(byId("trial-status"), [readable(error), requestId].filter(Boolean).join(" · "), true);
  } finally {
    state.trialBusy = false;
    byId("trial-form").querySelectorAll("button").forEach((button) => { button.disabled = byId("trial-service").disabled; });
  }
});

async function displayStream(response, output) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) throw new Error("流式响应提前中断。");
      pending += value;
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") return;
        const update = JSON.parse(data);
        if (update.error) throw new Error(update.error.message);
        output.append(update.choices?.[0]?.delta?.content ?? "");
      }
    }
  } finally {
    await reader.cancel();
  }
}

byId("model-detail").addEventListener("submit", (event) => {
  if (event.target.id === "request-search") {
    event.preventDefault();
    void renderRequests(state.model, new URLSearchParams(new FormData(event.target)));
  }
  if (event.target.id === "instance-logs") {
    event.preventDefault();
    const data = new FormData(event.target);
    const span = byId("request-search").elements.window.value;
    void renderLogs(state.model, data.get("pod"), data.get("container"), span);
  }
});

async function renderLogs(service, pod, container, span) {
  const output = byId("instance-log-output");
  output.textContent = "正在读取日志…";
  try {
    const { body } = await request(`${modelPath(service)}/instances/${encodeURIComponent(pod)}/logs?container=${encodeURIComponent(container)}&window=${span}`);
    const pre = document.createElement("pre");
    pre.textContent = body.text || "这个时段没有日志。";
    output.replaceChildren(pre);
  } catch (error) {
    output.textContent = readable(error);
  }
}
byId("trial-benchmark").addEventListener("click", () => {
  const model = state.services.find((item) => item.name === byId("trial-service").value);
  if (model?.phase === "Ready") openEditor("benchmark", model);
});
document.addEventListener("click", async (event) => {
  const button = event.target.closest("[data-copy]");
  if (!button) return;
  try {
    await navigator.clipboard.writeText(button.previousElementSibling.textContent);
    status(byId("notice"), "已复制。");
  } catch {
    status(byId("notice"), "无法访问剪贴板，请选中文字后复制。", true);
  }
});
byId("benchmark-list").addEventListener("click", (event) => {
  const id = event.target.closest("[data-run]")?.dataset.run;
  if (id) { state.run = id; void refresh({ manual: true }); }
});
byId("model-detail").addEventListener("click", async (event) => {
  const action = event.target.closest("[data-action]")?.dataset.action;
  if (!action || !state.model || dialog.open) return;
  const name = state.model;
  try {
    if (action === "verify") {
      const { body } = await request(`${modelPath(name)}/verify`, { method: "POST", data: {} });
      status(byId("notice"), body.success ? "实际调用验证通过。" : body.error, !body.success);
      await refresh();
      return;
    }
    const { body, etag } = await request(modelPath(name));
    if (state.model === name && activePage() === "models" && !dialog.open) openEditor(action, body, etag);
  } catch (error) {
    status(byId("notice"), readable(error), true);
  }
});
window.addEventListener("hashchange", () => {
  if (activePage() !== "keys") {
    byId("key-created").replaceChildren();
    byId("key-created").hidden = true;
    status(byId("key-status"), "");
  }
  void refresh();
});
setInterval(() => { if (!document.hidden && !dialog.open && activePage() !== "playground" &&
  activePage() !== "catalog" && !location.hash.endsWith("/diagnostics")) void refresh(); }, 10000);
void refresh();

function userAuth() {
  return { Authorization: "Bearer " + sessionToken };
}

function fillKeyServices(names) {
  const list = byId("key-service-list");
  const current = Array.from(list.querySelectorAll("input"), (input) => input.value);
  if (current.join("\0") === names.join("\0")) return;
  const selected = new Set(Array.from(list.querySelectorAll("input:checked"), (input) => input.value));
  list.replaceChildren(...names.map((name) => {
    const label = document.createElement("label");
    label.className = "check";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.name = "services";
    input.value = name;
    input.checked = selected.has(name);
    label.append(input, document.createTextNode(name));
    return label;
  }));
}

async function renderKeys(revision) {
  byId("session-user").textContent = sessionUser;
  const { body } = await request(`${api}/keys`, { headers: userAuth() });
  if (revision !== state.update) return;
  byId("key-list").innerHTML = table(["名称", "Key ID", "授权服务", "操作"], body.items.map((key) => [
    escapeHTML(key.name), escapeHTML(key.id), escapeHTML(key.services.join("、")),
    `<button type="button" data-revoke="${escapeHTML(key.id)}">撤销</button>`,
  ]), "暂无个人 Key。");
  if (!await loadServices(revision)) return;
  const names = state.services.map((model) => model.name);
  fillKeyServices(names);
  byId("key-create").querySelector("button").disabled = !names.length;
  byId("key-create").hidden = false;
  const note = byId("key-status");
  const empty = "创建 Key 前需要可选的模型服务。";
  if (!names.length && !note.textContent) status(note, empty);
  else if (note.textContent === empty) status(note, "");
}

async function refreshKeys() {
  const { body } = await request(`${api}/keys`, { headers: userAuth() });
  byId("key-list").innerHTML = table(["名称", "Key ID", "授权服务", "操作"], body.items.map((key) => [
    escapeHTML(key.name), escapeHTML(key.id), escapeHTML(key.services.join("、")),
    `<button type="button" data-revoke="${escapeHTML(key.id)}">撤销</button>`,
  ]), "暂无个人 Key。");
}

byId("key-create").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.target.querySelector("button");
  const secret = byId("key-created");
  button.disabled = true;
  secret.replaceChildren();
  secret.hidden = true;
  try {
    const fields = new FormData(event.target);
    const services = fields.getAll("services");
    if (!services.length) {
      status(byId("key-status"), "选择至少一个服务。", true);
      return;
    }
    const { body } = await request(`${api}/keys`, {
      method: "POST", headers: userAuth(), data: { name: fields.get("name"), services },
    });
    secret.innerHTML = `<p class="hint">复制并保存此 Key。完整 Key 仅显示一次，网关策略需要时间下发。</p>${commandBlock(body.key)}`;
    secret.hidden = false;
    status(byId("key-status"), "已签发，等待网关策略生效。");
    event.target.reset();
    await refreshKeys();
  } catch (error) {
    status(byId("key-status"), readable(error), true);
  } finally {
    button.disabled = false;
  }
});

byId("key-list").addEventListener("click", async (event) => {
  const button = event.target.closest("[data-revoke]");
  if (!button || !window.confirm("撤销此 Key 后，应用将无法继续用它调用模型。确认撤销？")) return;
  button.disabled = true;
  try {
    await request(`${api}/keys/${encodeURIComponent(button.dataset.revoke)}`, { method: "DELETE", headers: userAuth() });
    byId("key-created").replaceChildren();
    byId("key-created").hidden = true;
    status(byId("key-status"), "已提交撤销，等待网关策略生效。");
    await refreshKeys();
  } catch (error) {
    button.disabled = false;
    status(byId("key-status"), readable(error), true);
  }
});
