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

# FastAPI 创建网页后端应用，供 Uvicorn 加载，并接收下面登记的路由。
app = FastAPI(title="技术文档 Agentic RAG 问答系统")


class Question(BaseModel):
    # Pydantic Field 限制请求中的问题长度，后面的 Literal 限定允许的策略和检索模式。
    question: str = Field(min_length=2, max_length=600)
    policy: Literal["fixed", "planned", "react", "guided"] = "guided"
    mode: Literal["vector", "hybrid", "rerank", "weighted"] = "hybrid"

    # field_validator 把 trim 注册成前置校验器，先去掉首尾空白，再按 Question 的字段规则校验。
    @field_validator("question", mode="before")
    @classmethod
    def trim(cls, value):
        # isinstance 先识别字符串，只有字符串才调用 strip。其他输入交给 Pydantic 判断是否合法。
        return value.strip() if isinstance(value, str) else value


# app.get 登记网页读取配置状态的接口，页面据此决定是否提示用户配置模型。
@app.get("/api/status")
async def status():
    # configured 只检查模型连接配置是否有密钥，返回一个可安全用于页面提示的布尔值。
    return {"model_configured": configured()}


# app.post 登记问答入口，从经过校验的 Question 取参数并运行 Agent。
@app.post("/api/ask")
async def ask(body: Question):
    # configured 检查模型密钥，只有可配置的请求才初始化 Model 客户端。
    if not configured():
        # HTTPException 将模型不可用表示为 503，并告诉用户仍可查原文。
        raise HTTPException(503, "请在 C12 的 .env 设置 DEEPSEEK_API_KEY，或先使用查原文。")
    # Model 建立本次请求使用的生成模型客户端，并在其内部统计模型调用用量。
    model = Model()
    try:
        # FastMCP Client 连接独立的检索服务。退出异步上下文时会清理连接。
        async with Client(MCP_URL, timeout=40) as client:
            # 用 MCPBridge 包装 MCP 客户端，再让 agent.loop.run 按请求选择的策略检索和生成回答。
            return await run(body.question, body.policy, model, MCPBridge(client), retrieval_mode=body.mode)
    except Exception as exc:
        # 用 HTTPException 将工具或模型错误转换为前端可识别的 502，异常链仍保留原始错误。
        raise HTTPException(502, "问答失败。请检查模型配置及 MCP 检索服务。") from exc
    finally:
        # Model.close 释放模型客户端连接，无论问答成功还是抛错都要执行。
        await model.close()


# app.post 登记免模型密钥的查原文入口，直接把检索候选交还网页。
@app.post("/api/search")
async def search(body: Question):
    try:
        # FastMCP Client 在本次 HTTP 请求内打开检索服务连接。
        async with Client(MCP_URL, timeout=40) as client:
            # MCPBridge.call 远程调用 search_docs，从请求中传入查询词和检索方式。
            return await MCPBridge(client).call("search_docs", {
                "query": body.question, "mode": body.mode,
            })
    except Exception as exc:
        # HTTPException 将检索服务故障转换成前端可展示的 502 响应。
        raise HTTPException(502, "无法检索，请检查 MCP 服务与本地模型。") from exc


# StaticFiles 从 web 目录提供网页和静态资源，app.mount 在 API 路由之后挂载根路径。
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
