"""FastAPI 问答入口和本地演示页。"""
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastmcp import Client
from pydantic import BaseModel, Field, field_validator

from agent.bridge import MCPBridge
from agent.loop import run
from agent.model import Model, configured
from settings import MCP_URL, ROOT

app = FastAPI(title="技术文档排障助手")


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=600)
    policy: Literal["fixed", "planned", "react", "guided"] = "guided"
    mode: Literal["vector", "hybrid", "rerank", "weighted"] = "hybrid"

    @field_validator("question", mode="before")
    @classmethod
    def trim(cls, value):
        return value.strip() if isinstance(value, str) else value


@app.get("/api/status")
async def status():
    return {"model_configured": configured()}


@app.post("/api/ask")
async def ask(body: Question):
    if not configured():
        raise HTTPException(503, "请在 C12 的 .env 设置 DEEPSEEK_API_KEY，或先使用查原文。")
    model = Model()
    try:
        async with Client(MCP_URL, timeout=40) as client:
            return await run(body.question, body.policy, model, MCPBridge(client), retrieval_mode=body.mode)
    except Exception as exc:
        raise HTTPException(502, "问答失败。请检查模型配置及 MCP 检索服务。") from exc
    finally:
        await model.close()


@app.post("/api/search")
async def search(body: Question):
    try:
        async with Client(MCP_URL, timeout=40) as client:
            return await MCPBridge(client).call("search_docs", {
                "query": body.question, "mode": body.mode,
            })
    except Exception as exc:
        raise HTTPException(502, "无法检索，请检查 MCP 服务与本地模型。") from exc


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
