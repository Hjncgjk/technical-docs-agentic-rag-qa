"""建库、搜索、MCP 服务、问答页面及评测入口。"""
import argparse
import asyncio
import json
import sys

from settings import CACHE, MCP_URL


def emit(data):
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="C12 技术文档排障 Agent")
    sub = parser.add_subparsers(dest="action", required=True)
    index = sub.add_parser("build", help="读取固定版本文档并准备 FAISS 向量")
    index.add_argument("--rebuild", action="store_true")
    search = sub.add_parser("search", help="免模型 API 密钥的本地检索")
    search.add_argument("question")
    search.add_argument("--mode", choices=("vector", "hybrid", "rerank", "weighted"), default="hybrid")
    search.add_argument("-k", type=int, default=5)
    for action, port in (("mcp", 8514), ("serve", 8513)):
        service = sub.add_parser(action)
        service.add_argument("--host", default="127.0.0.1")
        service.add_argument("--port", type=int, default=port)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--skip-rerank", action="store_true")
    live = sub.add_parser("evaluate-live")
    live.add_argument("--limit", type=int, choices=range(1, 21), metavar="1-20")
    probe = sub.add_parser("mcp-smoke", help="独立 MCP 客户端试跑 Search 和 Read")
    probe.add_argument("question")
    args = parser.parse_args()

    if args.action in ("build", "search", "mcp", "evaluate"):
        from rag.retrieval import Index
        from rag.corpus import load_corpus
        from settings import EMBEDDING
        chunks = load_corpus()
        print(f"载入 {len(chunks)} 个固定版本片段，嵌入模型 {EMBEDDING}", file=sys.stderr, flush=True)
        if args.action == "evaluate":
            from evals.evaluate import groups, questions
            for q in questions():
                groups(q, chunks)
        prepared = Index(chunks=chunks, rebuild=getattr(args, "rebuild", False))
        if args.action == "build":
            emit({"chunks": len(prepared.chunks), "embedding": prepared.models.name,
                  "cache": str(CACHE)})
        elif args.action == "search":
            emit([chunk.summary() for chunk in prepared.search(args.question, args.k, args.mode)])
        elif args.action == "mcp":
            from mcp_server import create_server
            create_server(prepared).run(transport="http", host=args.host, port=args.port)
        else:
            from evals.evaluate import offline, save
            result = offline(prepared, ("vector", "hybrid") if args.skip_rerank else
                             ("vector", "hybrid", "rerank"))
            path = save("offline.json", result)
            emit({"file": str(path), "selected": result["selected"], "holdout": {
                name: {k: v for k, v in row.items() if k != "details"}
                for name, row in result["results"]["holdout"].items()}})
    elif args.action == "serve":
        import uvicorn
        uvicorn.run("api:app", host=args.host, port=args.port)
    else:
        asyncio.run(run_remote(args))


async def run_remote(args):
    from fastmcp import Client
    from agent.bridge import MCPBridge
    from agent.model import Model, configured
    from evals.evaluate import online, save
    if args.action == "evaluate-live" and not configured():
        raise ValueError("请先配置 C12 的模型 API key。")
    async with Client(MCP_URL, timeout=40) as client:
        bridge = MCPBridge(client)
        if args.action == "mcp-smoke":
            tools = await bridge.schemas()
            hits = await bridge.call("search_docs", {"query": args.question})
            first = await bridge.call("read_chunk", {"chunk_id": hits["hits"][0]["id"]}) if hits["hits"] else None
            emit({"tools": [row["function"]["name"] for row in tools], "first_chunk": first})
        else:
            path = CACHE / "offline.json"
            if not path.is_file():
                raise ValueError("先运行 evaluate，锁定检索配置。")
            selected = json.loads(path.read_text(encoding="utf-8"))["selected"]
            result = await online(client, Model, selected, args.limit)
            emit({"file": str(save("online.json", result))})


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
