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
    query: str = Field(min_length=2, max_length=600)
    project: Literal["fastapi", "pydantic"] | None = None


async def plan(model, question: str) -> list[PlannedQuery]:
    message = await model.next([
        {"role": "system", "content": PLAN},
        {"role": "user", "content": json.dumps({"question": question}, ensure_ascii=False)},
    ])
    try:
        rows = json_object(message.get("content") or "").get("queries")
        if isinstance(rows, list) and 1 <= len(rows) <= 3:
            result = [PlannedQuery.model_validate(row) for row in rows]
            deduplicated = {(q.query, q.project): q for q in result if q.query.strip()}
            if deduplicated:
                return list(deduplicated.values())
    except ValueError:
        pass
    return [PlannedQuery(query=question.strip())]
