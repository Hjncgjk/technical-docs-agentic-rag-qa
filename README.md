# 技术文档排障助手 · Agentic RAG

用中文提问，检索固定版本的 FastAPI 和 Pydantic 原文，在答案旁查看引用、文档版本和工具轨迹。首版收录 FastAPI 0.115.12 与 Pydantic v2.11.7 的选定教程和示例源码，随项目保留许可证。每份文档用上游 Git blob 校验。本项目的一组跨文档问题是「Pydantic v2 怎样读取 ORM 对象属性？FastAPI 路由怎样声明输出模型？」

## 本地启动

需要 Python 3.12。首次建库获取 BGE-M3 权重，CPU 也可运行。默认的密集向量模型固定到 `5617a9f61b028005a4858fdac845db406aefb181`。重排配置用 BGE Cross-Encoder，首次使用重排也会下载对应权重。可用 `C12_EMBEDDING_MODEL` 和 `C12_RERANK_MODEL` 指向本地模型目录。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py build
.\.venv\Scripts\python.exe main.py search "Pydantic v2 ORM from_attributes"
```

保持 MCP 服务窗口运行。另开一个终端，从同一目录启动问答页。

```powershell
# 终端一
.\.venv\Scripts\python.exe main.py mcp

# 终端二
.\.venv\Scripts\python.exe main.py serve
```

访问 [本地问答页](http://127.0.0.1:8513)。只查原文无需 API key。生成回答前复制 `.env.example` 为 `.env`，填写 `DEEPSEEK_API_KEY`，然后重启问答服务。兼容接口可设置 `C12_LLM_BASE_URL`、`C12_LLM_MODEL` 和 `C12_LLM_API_KEY`。

已有 C12 运行环境时，也可在仓库根目录分别执行 `./run.ps1 -Action mcp` 和 `./run.ps1 -Action serve`。

独立 MCP 客户端接入地址为 `http://127.0.0.1:8514/mcp`，传输方式为 Streamable HTTP。快速验证：

```powershell
.\.venv\Scripts\python.exe main.py mcp-smoke "FastAPI response_model"
```

网页的 **英文查询规划** 会把复合问题拆成英文子查询，按库检索后轮流选取候选。切换到该策略时，页面自动选中 **加权混合 + RRF**。加权融合给向量排名权重 `1.0`，给 BM25 排名权重 `0.25`。[优化实验与数据](检索优化报告.md)

## 代码阅读顺序

1. `main.py` 对照建库、搜索、服务和评测的正常入口。
2. `rag/corpus.py` 读取锁定快照。片段保留文件、版本及 GitHub 行号链接。
3. `rag/retrieval.py` 用 BGE-M3 编码，FAISS 做向量召回，BM25 匹配关键词，RRF 按名次合并两路候选。可对前 12 个候选做 Cross-Encoder 重排。
4. `mcp_server.py` 挂载两个工具。search_docs 返回候选摘要，read_chunk 返回完整的可引用原文。
5. `agent/bridge.py` 从 FastMCP 客户端发现工具并交给模型的 Tool Calling 接口。 `agent/loop.py` 接受模型动作、执行 MCP 工具、把工具结果放进消息，直到生成结构化答案或达到上限。guided 在候选答案阶段额外核对覆盖情况，缺少证据时定向补查。
6. `api.py` 把答案、引用、耗时和工具轨迹供给网页。轨迹记录工具调用、命中的片段和覆盖检查触发的查询。

## Docker

```powershell
docker compose up --build
```

Windows 也可使用独立的 `docker-compose up --build`。模型和索引缓存分别放在命名卷中。如果工作区已准备 `.cache/bge-m3`，检索容器会通过只读挂载复用该模型目录。初次启动需等待建库。

## 评测

固定题库包含 40 道开发题和 20 道留出题，每条答案标注必要证据。检索脚本在开发集比较 vector、hybrid 和 rerank，再用选定设置跑留出集。在线脚本比较固定检索、英文查询规划、ReAct、ReAct 加证据检查，分别保存答案、工具行为、用量和逐题模型评审。

```powershell
.\.venv\Scripts\python.exe main.py evaluate
.\.venv\Scripts\python.exe main.py evaluate-live
.\.venv\Scripts\python.exe -m unittest -v
```

初次可以 `evaluate --skip-rerank` 跳过重排权重准备。 `evaluate-live` 需要 MCP 服务和已配置的生成模型，使用刚刚锁定的检索方案。 `evaluate-live --limit 2` 仅用于功能验收。原始结果保存在 `.cache/offline.json` 和 `.cache/online.json`。

测试和真实实验记录见 [评测报告](评测报告.md)。
