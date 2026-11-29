"""建库、搜索、MCP 服务、问答页面及评测入口。"""
import argparse
import asyncio
import json
import sys

from settings import CACHE, MCP_URL


# 把命令结果统一输出为可读的 JSON，方便终端查看或被其他脚本读取。
def emit(data):
    # json.dumps 保留中文并缩进 JSON，print 把序列化结果写到标准输出。
    print(json.dumps(data, ensure_ascii=False, indent=2))


# 解析命令行，根据子命令决定在本进程建索引、启动服务，还是发起远程调用。
def main():
    # ArgumentParser 统一处理命令行帮助和参数校验。
    parser = argparse.ArgumentParser(description="技术文档 Agentic RAG 问答系统")
    # add_subparsers 要求调用者选择一个子命令，并将所选名称保存在 args.action。
    sub = parser.add_subparsers(dest="action", required=True)
    # add_parser 注册 build 入口，并说明它准备的是固定文档快照的索引。
    index = sub.add_parser("build", help="读取固定版本文档并准备 FAISS 向量")
    # add_argument 用布尔开关控制是否放弃已有缓存并重建。
    index.add_argument("--rebuild", action="store_true")
    # add_parser 注册可绕过生成模型的本地搜索入口。
    search = sub.add_parser("search", help="免模型 API 密钥的本地检索")
    # 用 add_argument 要求一个位置参数，作为后续传给 Index.search 的查询词。
    search.add_argument("question")
    # 为 --mode 注册允许的四个检索分支，让 argparse 提前拦截未知值。
    search.add_argument("--mode", choices=("vector", "hybrid", "rerank", "weighted"), default="hybrid")
    # 把 -k 注册成整数选项，省略时使用 5 条候选的预算。
    search.add_argument("-k", type=int, default=5)
    for action, port in (("mcp", 8514), ("serve", 8513)):
        # 复用 add_parser 为两个服务分别注册入口。
        service = sub.add_parser(action)
        # add_argument 允许覆盖监听地址，本地运行默认只接受本机连接。
        service.add_argument("--host", default="127.0.0.1")
        # 通过 add_argument 为每个服务提供不同的默认端口，方便同时启动。
        service.add_argument("--port", type=int, default=port)
    # add_parser 注册只根据标注证据评估检索的入口。
    evaluate = sub.add_parser("evaluate")
    # 通过 add_argument 允许跳过重排，方便先验证密集与关键词检索。
    evaluate.add_argument("--skip-rerank", action="store_true")
    # add_parser 注册调用真实模型的评测入口。
    live = sub.add_parser("evaluate-live")
    # range 给 add_argument 提供 1 至 20 的题量选项，方便先跑少量题验证链路。
    live.add_argument("--limit", type=int, choices=range(1, 21), metavar="1-20")
    # add_parser 注册独立的 MCP 冒烟测试入口。
    probe = sub.add_parser("mcp-smoke", help="独立 MCP 客户端试跑 Search 和 Read")
    # 冒烟入口也用 add_argument 接受用户想要验证的查询词。
    probe.add_argument("question")
    # parse_args 读取当前命令行，并按前面声明的类型、选项和必填规则校验。
    args = parser.parse_args()

    if args.action in ("build", "search", "mcp", "evaluate"):
        from rag.retrieval import Index
        from rag.corpus import load_corpus
        from settings import EMBEDDING
        # load_corpus 读固定版本的文档并切片，供下面的几个本地子命令共用。
        chunks = load_corpus()
        # len 统计片段数，print 把初始化信息写到 stderr，让 stdout 保持适合输出 JSON。
        print(f"载入 {len(chunks)} 个固定版本片段，嵌入模型 {EMBEDDING}", file=sys.stderr, flush=True)
        if args.action == "evaluate":
            from evals.evaluate import groups, questions
            # questions 读取固定题库供离线评测逐题检查。
            for q in questions():
                # groups 将题目标注映射到语料片段，无法映射时提前报出问题。
                groups(q, chunks)
        # getattr 给没有 --rebuild 的子命令提供默认值，Index 用语料和这个开关准备检索索引。
        prepared = Index(chunks=chunks, rebuild=getattr(args, "rebuild", False))
        if args.action == "build":
            # len 统计实际片段数，emit 输出建库结果供用户确认语料和模型。
            emit({"chunks": len(prepared.chunks), "embedding": prepared.models.name,
                  # str 把 Path 对象转换为可被 JSON 序列化的路径字符串。
                  "cache": str(CACHE)})
        elif args.action == "search":
            # Index.search 在本进程查候选，Chunk.summary 生成预览和来源，emit 输出列表供终端阅读。
            emit([chunk.summary() for chunk in prepared.search(args.question, args.k, args.mode)])
        elif args.action == "mcp":
            from mcp_server import create_server
            # create_server 把索引上的方法注册成 MCP 工具，再用 run 启动 Streamable HTTP 服务。
            create_server(prepared).run(transport="http", host=args.host, port=args.port)
        else:
            from evals.evaluate import offline, save
            # offline 比较允许的检索方式，并用选定方式评测留出题。
            result = offline(prepared, ("vector", "hybrid") if args.skip_rerank else
                             ("vector", "hybrid", "rerank"))
            # save 保存完整逐题结果，供真实模型评测读取选中的检索配置。
            path = save("offline.json", result)
            # str 把报告路径转成文本，emit 输出避开逐题明细的终端简报。
            emit({"file": str(path), "selected": result["selected"], "holdout": {
                # row.items 逐项读取某方案的指标，details 已在完整报告中保存。
                name: {k: v for k, v in row.items() if k != "details"}
                for name, row in result["results"]["holdout"].items()}})  # items 遍历留出集中的各检索方案。
    elif args.action == "serve":
        import uvicorn
        # uvicorn.run 加载 api.py 中的 FastAPI 应用，提供网页和问答接口。
        uvicorn.run("api:app", host=args.host, port=args.port)
    else:
        # run_remote 封装与 MCP 服务的异步交互，asyncio.run 创建事件循环来执行它。
        asyncio.run(run_remote(args))


# 作为独立 MCP 客户端，按命令试跑检索工具或调用真实模型评测。
async def run_remote(args):
    from fastmcp import Client
    from agent.bridge import MCPBridge
    from agent.model import Model, configured
    from evals.evaluate import online, save
    # configured 检查模型连接是否有密钥。MCP 冒烟测试可以免密钥运行。
    if args.action == "evaluate-live" and not configured():
        # ValueError 在建立 MCP 连接前报告缺失的模型配置。
        raise ValueError("请先配置 C12 的模型 API key。")
    # FastMCP Client 负责连接 MCP 服务，离开 async with 后自动关闭连接。
    async with Client(MCP_URL, timeout=40) as client:
        # MCPBridge 集中处理工具发现、调用及返回数据解析，供冒烟测试直接复用。
        bridge = MCPBridge(client)
        if args.action == "mcp-smoke":
            # schemas 读取服务器的工具清单，核对客户端能发现该项目的两个工具。
            tools = await bridge.schemas()
            # MCPBridge.call 按名称远程执行 search_docs，查到的候选包含可继续读取的片段 ID。
            hits = await bridge.call("search_docs", {"query": args.question})
            # 有候选时，再用 call 执行 read_chunk 并读取首个片段全文，验证第二个工具。
            first = await bridge.call("read_chunk", {"chunk_id": hits["hits"][0]["id"]}) if hits["hits"] else None
            # emit 把发现的工具名称和首条原文一起输出，便于检查完整链路。
            emit({"tools": [row["function"]["name"] for row in tools], "first_chunk": first})
        else:
            path = CACHE / "offline.json"
            # Path.is_file 检查用来锁定检索策略的离线报告是否已经写出。
            if not path.is_file():
                # ValueError 指明补齐该报告的子命令，避免随意选择线上评测的检索策略。
                raise ValueError("先运行 evaluate，锁定检索配置。")
            # read_text 读取报告，json.loads 解析出已选定的检索设置，保持评测条件一致。
            selected = json.loads(path.read_text(encoding="utf-8"))["selected"]
            # online 用当前 MCP 连接和 Model 工厂在同一批题上评估各问答策略。
            result = await online(client, Model, selected, args.limit)
            # save 写入逐题报告，再用 str 和 emit 把报告位置输出给用户。
            emit({"file": str(save("online.json", result))})


if __name__ == "__main__":
    try:
        # 只有脚本作为入口运行时才调用 main，供测试导入时保留函数定义。
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        # str 提取错误文字，SystemExit 让命令以简洁的错误提示和非零状态结束。
        raise SystemExit(str(exc)) from None
