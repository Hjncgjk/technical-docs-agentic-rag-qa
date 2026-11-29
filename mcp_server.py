"""FastMCP 提供两个只读工具，浏览文档快照不依赖生成模型。"""
import asyncio
from typing import Annotated, Literal

from fastmcp import FastMCP
from pydantic import Field

from rag.retrieval import Index


# 把准备好的 Index 对象接到 MCP 服务，向客户端提供候选检索与全文读取。
def create_server(index: Index) -> FastMCP:
    # FastMCP 创建服务对象，后续由 main.py 调用其 run 方法开始监听请求。
    server = FastMCP("C12 Technical Docs")
    # asyncio.Lock 让多个客户端的检索请求排队，避免同时在这个索引上执行模型计算。
    search_slot = asyncio.Lock()

    # 注册 search_docs，提供按检索方式和文档库找候选的入口。
    @server.tool
    async def search_docs(
        # Field 要求查询长度为 2 到 600 个字符，让 FastMCP 在执行前验证输入。
        query: Annotated[str, Field(min_length=2, max_length=600)],
        # Field 限制返回 1 到 20 个候选，默认用 5 个控制后续阅读量。
        k: Annotated[int, Field(ge=1, le=20)] = 5,
        project: Literal["fastapi", "pydantic"] | None = None,
        mode: Literal["vector", "hybrid", "rerank", "weighted"] = "hybrid",
    ) -> dict:
        """Search versioned technical docs. Use original symbol names and error text when available."""
        async with search_slot:
            # asyncio.to_thread 在线程中运行同步的 Index.search，避免计算阻塞 MCP 的异步事件循环。
            chunks = await asyncio.to_thread(index.search, query, k, mode, project)
        # Chunk.summary 只整理 ID、来源和预览，让客户端先筛候选，再按需获取全文。
        return {"hits": [chunk.summary() for chunk in chunks]}

    # 注册 read_chunk，让客户端按候选 ID 请求全文。
    @server.tool  # 下方 Field 要求片段 ID 为 16 位十六进制字符串。
    def read_chunk(chunk_id: Annotated[str, Field(pattern=r"^[a-f0-9]{16}$")]) -> dict:
        """Read a full original passage by an ID returned by search_docs."""
        # Index.read 用 ID 从已加载的索引里查原文，返回可供模型引用的结构化片段。
        return index.read(chunk_id)

    return server
