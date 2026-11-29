// querySelector 找到问答表单，稍后用它监听用户提交。
const form = document.querySelector("#question-form");
// 单独定位问题框，点击示例时可以直接填入问题。
const question = document.querySelector("#question");
// 找到主结果区，用于切换加载提示、答案和错误信息。
const result = document.querySelector("#result");
// 找到来源列表，检索候选和答案引用都会加载到这里。
const sources = document.querySelector("#sources");
// 找到步骤列表，供 renderTrace 追加工具调用记录。
const trace = document.querySelector("#trace");
// 通过 querySelector 取得无来源时显示的占位提示。
const sourceEmpty = document.querySelector("#source-empty");
// 单独取得无轨迹时的占位提示，普通检索也能独立展示来源。
const traceEmpty = document.querySelector("#trace-empty");

// 创建一个带文本和可选样式的元素，供答案、引用、轨迹等渲染函数共用。
function element(tag, text, className) {
  // createElement 新建节点。使用 textContent 写入文本，浏览器会按文字显示返回内容。
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

// querySelectorAll 找出所有示例问题按钮，为每个按钮绑定点击处理。
for (const example of document.querySelectorAll("#examples button")) {
  // addEventListener 注册回调，点击后把示例填入问题框。
  example.addEventListener("click", () => {
    question.value = example.textContent;
    // focus 让用户可以直接编辑默认问题。
    question.focus();
  });
}

// addEventListener 监听策略选择变化，选择英文查询规划时自动搭配评测中的加权混合检索。
form.elements.policy.addEventListener("change", () => {
  if (form.elements.policy.value === "planned") form.elements.mode.value = "weighted";
});

// 将搜索候选或答案引用渲染为来源列表，显示版本、行号和可展开的片段文字。
function renderSources(items) {
  sourceEmpty.hidden = items.length !== 0;
  for (const item of items) {
    // createElement 创建一个来源专用的列表项。
    const row = document.createElement("li");
    // element 先写入链接标题，地址通过后面的检查后再绑定。
    const link = element("a", item.heading);
    try {
      // URL 解析来源地址，检查协议和域名后再设为可打开的 GitHub 链接。
      const url = new URL(item.url);
      if (url.protocol === "https:" && url.hostname === "github.com") {
        link.href = url.href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
      }
    } catch { /* Keep the heading visible if a source link is malformed. */ }
    // element 创建版本与行号说明，append 把它和标题一起挂到当前来源条目。
    row.append(link, element("div", `${item.project} ${item.version} · 第 ${item.start}–${item.end} 行`, "meta"));
    // createElement 创建折叠区，让长证据在用户主动展开时才显示。
    const details = document.createElement("details");
    // 用 element 生成折叠标题，再通过 append 把标题和正文都装进折叠区。
    details.append(element("summary", item.text ? "查看引用片段" : "查看摘要"),
      // 有全文时优先使用全文，只有搜索候选时显示预览。
      element("pre", item.text || item.preview || ""));
    // append 将折叠区挂到当前来源条目。
    row.append(details);
    // 将完成的条目追加到来源列表，保持后端给出的顺序。
    sources.append(row);
  }
}

// 按实际执行顺序将工具轨迹显示在页面上，让读者看到每一步动作和耗时。
function renderTrace(items) {
  traceEmpty.hidden = items.length !== 0;
  for (const step of items) {
    // element 新建轨迹条目，把工具名和毫秒数放在可扫描的首行。
    const row = element("li", `${step.origin === "coverage_check" ? "补查" : step.tool} · ${step.ms} ms`);
    // 详情优先显示错误或查询词，其他情况下用 join 把片段 ID 拼成一行。
    row.append(element("div", step.error || step.query || step.ids.join("、"), "meta"));
    // append 把条目添加到轨迹区，保持与后端一致的步骤顺序。
    trace.append(row);
  }
}

// addEventListener 注册异步提交处理。按提交按钮决定调用检索还是问答接口，随后更新页面。
form.addEventListener("submit", async event => {
  // preventDefault 阻止浏览器整页提交，页面接下来用 fetch 发请求。
  event.preventDefault();
  const mode = event.submitter?.value === "search" ? "search" : "ask";
  // FormData 读取表单字段，Object.fromEntries 把条目拼成可以序列化的请求对象。
  const params = Object.fromEntries(new FormData(form));
  // trim 去掉两边空白，再判断问题字符数是否满足后端的最短长度要求。
  if (params.question.trim().length < 2) {
    // 用 element 创建输入提示，并通过 replaceChildren 放进结果区。
    result.replaceChildren(element("p", "请输入至少两个字符。"));
    return;
  }
  // querySelectorAll 找出表单中的按钮，用展开语法保存为后续可反复遍历的数组。
  const buttons = [...form.querySelectorAll("button")];
  // forEach 在请求期间暂时禁用按钮，防止用户重复提交。
  buttons.forEach(button => { button.disabled = true; });
  // replaceChildren 清掉上轮的来源，避免把旧证据误认为本轮检索结果。
  sources.replaceChildren();
  // 同时清掉旧工具轨迹，新请求完成后再填入。
  trace.replaceChildren();
  sourceEmpty.hidden = false;
  traceEmpty.hidden = false;
  // element 创建当前模式对应的进度提示，replaceChildren 用它替换上轮答案。
  result.replaceChildren(element("p", mode === "ask" ? "正在查证并组织答案…" : "正在检索文档…"));
  try {
    // JSON.stringify 编码参数，fetch 把请求交给 FastAPI 的 /api/search 或 /api/ask。
    const response = await fetch(`/api/${mode}`, {
      // 使用 JSON 编码的请求体，供 FastAPI 按 Question 模型解析。
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params)
    });
    // response.json 解析同一接口返回的结果或结构化报错详情。
    const data = await response.json();
    // 失败响应封成 Error，让下面的 catch 统一展示提示。
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "输入格式无效。");
    if (mode === "search") {
      // 用 element 创建标题和命中数量，再通过 replaceChildren 替换加载提示。
      result.replaceChildren(element("h2", "检索结果"), element("p", `找到 ${data.hits.length} 个候选片段。`));
      // renderSources 接收搜索返回的预览，统一展示候选的来源信息。
      renderSources(data.hits);
    } else {
      const labels = { answered:"回答", partial:"部分回答", insufficient:"证据不足", direct:"直接回答" };
      // element 把回答状态、正文和用量变成页面节点，replaceChildren 用它们替换加载提示。
      result.replaceChildren(element("h2", labels[data.status]), element("p", data.answer, "answer"),
        // 用一个详情节点展示延迟与 token 数，用量缺失时保留占位符。
        element("p", `${data.elapsed_ms} ms · ${data.total_tokens ?? "—"} tokens`, "meta"));
      // renderSources 展示模型实际引用的原文。
      renderSources(data.citations);
      // renderTrace 展示 Agent 执行过的检索、阅读和补查流程。
      renderTrace(data.trace);
    }
  } catch (error) {
    // element 把错误信息写为文本节点，replaceChildren 用它更新结果区。
    result.replaceChildren(element("p", error.message));
  } finally {
    // forEach 重新启用按钮，请求成功或失败都允许继续提问。
    buttons.forEach(button => { button.disabled = false; });
  }
});

// fetch 在页面加载后询问模型配置状态。
fetch("/api/status")
  // 第一个 then 等待 HTTP 响应，用 response.json 把内容解析为对象。
  .then(response => response.json())
  // 第二个 then 用解析后的状态更新页面提示框。
  .then(data => {
    // querySelector 找到状态提示位置，根据 model_configured 告诉用户可以使用哪些功能。
    document.querySelector("#model-status").textContent = data.model_configured ? "模型已配置" : "模型未配置 · 可查原文";
  })
  // catch 在请求失败时更新相同的状态位置，让页面显示服务暂不可用。
  .catch(() => { document.querySelector("#model-status").textContent = "服务暂不可用"; });
