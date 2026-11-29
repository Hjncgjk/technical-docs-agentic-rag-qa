"""把一个技术问题改写为少量针对英文文档的检索子查询。"""
import json
from typing import Literal

from pydantic import BaseModel, Field

from .loop import json_object

PLAN = """You generate retrieval queries for the English FastAPI and Pydantic official documentation.
Use only the user's question as input. Return JSON with a queries array (one to three entries).
Each entry has query (a concise English search phrase) and project (fastapi, pydantic, or null).
Use one entry per independent information need. A simple question needs one entry.
Preserve exact API names and versions from the question. When confident, add relevant English API names
or error terms as search keywords. Do not write an answer. Do not add information needs the user did not ask for.
Use project only when that individual query is clearly about that library. Output JSON only."""


class PlannedQuery(BaseModel):
    # Field() 限制子查询长度，使它符合 MCP 搜索工具接受的输入范围。
    query: str = Field(min_length=2, max_length=600)
    project: Literal["fastapi", "pydantic"] | None = None


# 把用户问题改写成少量英文子查询，便于匹配原版技术文档。
async def plan(model, question: str) -> list[PlannedQuery]:
    # model.next() 把查询规划提示词和用户问题交给模型，获取结构化子查询草稿。
    message = await model.next([
        {"role": "system", "content": PLAN},
        # json.dumps() 把原问题组织成 JSON 字符串，同时保留中文原文。
        {"role": "user", "content": json.dumps({"question": question}, ensure_ascii=False)},
    ])
    try:
        # get() 取模型文本，json_object() 解析为字典，再用 get() 读取 queries 字段。
        rows = json_object(message.get("content") or "").get("queries")
        # isinstance() 和 len() 检查其是否为含 1–3 项的数组，以维持检索预算。
        if isinstance(rows, list) and 1 <= len(rows) <= 3:
            # model_validate() 校验每一项的查询文本和可选项目名，得到可直接使用的对象。
            result = [PlannedQuery.model_validate(row) for row in rows]
            # strip() 过滤全为空白的查询，再按查询文本及项目的组合去重。
            deduplicated = {(q.query, q.project): q for q in result if q.query.strip()}
            if deduplicated:
                # values() 取去重后的查询对象，list() 转为调用方可遍历的列表。
                return list(deduplicated.values())
    except ValueError:
        pass
    # 模型计划不合规时，用 strip() 清理原问题，再构造 PlannedQuery 保持检索可继续。
    return [PlannedQuery(query=question.strip())]
