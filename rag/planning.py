"""面向技术文档的轻量查询拆解与候选合并。"""
import re
from typing import TypeVar

SENTENCE_END = re.compile(r"[?？;；]")
CLAUSE = re.compile(r"[，,]\s*|(?<=\))\s*(?:以及|和)\s*(?=[A-Za-z_])")
BOILERPLATE = re.compile(r"^(?:这两|两者|二者)?(?:分别|各自|都)?(?:要)?(?:怎么|如何|怎样|用什么|应该怎么|应该分别用什么|各是什么|是什么).{0,10}$")
MULTIPLE = re.compile(r"分别|各自|同时|以及|再单独|还要|又要|既要|而\s|，而")
LEADING = re.compile(r"^(?:以及|另外|再单独|同时|又要|既要|还要|而)\s*")


def project_scope(query: str) -> str | None:
    lower = query.casefold()
    fastapi = "fastapi" in lower
    pydantic = "pydantic" in lower
    if fastapi or pydantic:
        return ("fastapi" if fastapi else "pydantic") if fastapi != pydantic else None
    if re.search(r"\b(?:orm|basemodel|model_dump|model_validate)\b", lower) and (
            "迁移" in query or re.search(r"\bv[12]\b", lower)):
        return "pydantic"
    return None


def split_query(query: str) -> list[str]:
    """只从问题文本派生子查询，单问句保留原始输入。"""
    query = query.strip()
    sentences = [s.strip() for s in SENTENCE_END.split(query) if s.strip()]
    substantive = [s for s in sentences if not BOILERPLATE.fullmatch(s)]
    if len(substantive) > 1:
        return substantive if len(substantive) <= 3 else [query]
    # 同一问句里出现“分别”等信号时，保留有实质内容的分句。
    if MULTIPLE.search(query):
        clauses = [LEADING.sub("", part.strip()) for part in CLAUSE.split(
            substantive[0] if substantive else query
        )]
        clauses = [part for part in clauses if len(part) >= 8 and not BOILERPLATE.fullmatch(part)]
        if 2 <= len(clauses) <= 3:
            return clauses
        # 多个代码符号共同受后缀约束时，让每个符号保留版本与任务语境。
        matches = list(re.finditer(r"[A-Za-z_]\w*\(\)", query))
        if 2 <= len(matches) <= 3 and re.search(r"分别|各自", query):
            prefix, suffix = query[:matches[0].start()], query[matches[-1].end():]
            return [f"{prefix}{match.group()}{suffix}" for match in matches]
    return [query]


Item = TypeVar("Item", int, str)


def interleave(rankings: list[list[Item]], k: int) -> list[Item]:
    """轮流给各子问题留出席位，重复片段只取一次。"""
    seen = set()
    merged = []
    for rank in range(max((len(ranking) for ranking in rankings), default=0)):
        for ranking in rankings:
            if rank >= len(ranking) or ranking[rank] in seen:
                continue
            item = ranking[rank]
            seen.add(item)
            merged.append(item)
            if len(merged) == k:
                return merged
    return merged
