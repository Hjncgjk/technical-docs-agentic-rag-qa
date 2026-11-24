const form = document.querySelector("#question-form");
const question = document.querySelector("#question");
const result = document.querySelector("#result");
const sources = document.querySelector("#sources");
const trace = document.querySelector("#trace");
const sourceEmpty = document.querySelector("#source-empty");
const traceEmpty = document.querySelector("#trace-empty");

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

for (const example of document.querySelectorAll("#examples button")) {
  example.addEventListener("click", () => {
    question.value = example.textContent;
    question.focus();
  });
}

form.elements.policy.addEventListener("change", () => {
  if (form.elements.policy.value === "planned") form.elements.mode.value = "weighted";
});

function renderSources(items) {
  sourceEmpty.hidden = items.length !== 0;
  for (const item of items) {
    const row = document.createElement("li");
    const link = element("a", item.heading);
    try {
      const url = new URL(item.url);
      if (url.protocol === "https:" && url.hostname === "github.com") {
        link.href = url.href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
      }
    } catch { /* Keep the heading visible if a source link is malformed. */ }
    row.append(link, element("div", `${item.project} ${item.version} · 第 ${item.start}–${item.end} 行`, "meta"));
    const details = document.createElement("details");
    details.append(element("summary", item.text ? "查看引用片段" : "查看摘要"),
      element("pre", item.text || item.preview || ""));
    row.append(details);
    sources.append(row);
  }
}

function renderTrace(items) {
  traceEmpty.hidden = items.length !== 0;
  for (const step of items) {
    const row = element("li", `${step.origin === "coverage_check" ? "补查" : step.tool} · ${step.ms} ms`);
    row.append(element("div", step.error || step.query || step.ids.join("、"), "meta"));
    trace.append(row);
  }
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  const mode = event.submitter?.value === "search" ? "search" : "ask";
  const params = Object.fromEntries(new FormData(form));
  if (params.question.trim().length < 2) {
    result.replaceChildren(element("p", "请输入至少两个字符。"));
    return;
  }
  const buttons = [...form.querySelectorAll("button")];
  buttons.forEach(button => { button.disabled = true; });
  sources.replaceChildren();
  trace.replaceChildren();
  sourceEmpty.hidden = false;
  traceEmpty.hidden = false;
  result.replaceChildren(element("p", mode === "ask" ? "正在查证并组织答案…" : "正在检索文档…"));
  try {
    const response = await fetch(`/api/${mode}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "输入格式无效。");
    if (mode === "search") {
      result.replaceChildren(element("h2", "检索结果"), element("p", `找到 ${data.hits.length} 个候选片段。`));
      renderSources(data.hits);
    } else {
      const labels = { answered:"回答", partial:"部分回答", insufficient:"证据不足", direct:"直接回答" };
      result.replaceChildren(element("h2", labels[data.status]), element("p", data.answer, "answer"),
        element("p", `${data.elapsed_ms} ms · ${data.total_tokens ?? "—"} tokens`, "meta"));
      renderSources(data.citations);
      renderTrace(data.trace);
    }
  } catch (error) {
    result.replaceChildren(element("p", error.message));
  } finally {
    buttons.forEach(button => { button.disabled = false; });
  }
});

fetch("/api/status")
  .then(response => response.json())
  .then(data => {
    document.querySelector("#model-status").textContent = data.model_configured ? "模型已配置" : "模型未配置 · 可查原文";
  })
  .catch(() => { document.querySelector("#model-status").textContent = "服务暂不可用"; });
