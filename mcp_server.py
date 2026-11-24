"""FastMCP 提供两个只读工具，浏览文档快照不依赖生成模型。"""
import asyncio
from typing import Annotated, Literal

from fastmcp import FastMCP
from pydantic import Field

from rag.retrieval import Index


def create_server(index: Index) -> FastMCP:
    server = FastMCP("C12 Technical Docs")
    search_slot = asyncio.Lock()

    @server.tool
    async def search_docs(
        query: Annotated[str, Field(min_length=2, max_length=600)],
        k: Annotated[int, Field(ge=1, le=20)] = 5,
        project: Literal["fastapi", "pydantic"] | None = None,
        mode: Literal["vector", "hybrid", "rerank", "weighted"] = "hybrid",
    ) -> dict:
        """Search versioned technical docs. Use original symbol names and error text when available."""
        async with search_slot:
            chunks = await asyncio.to_thread(index.search, query, k, mode, project)
        return {"hits": [chunk.summary() for chunk in chunks]}

    @server.tool
    def read_chunk(chunk_id: Annotated[str, Field(pattern=r"^[a-f0-9]{16}$")]) -> dict:
        """Read a full original passage by an ID returned by search_docs."""
        return index.read(chunk_id)

    return server
