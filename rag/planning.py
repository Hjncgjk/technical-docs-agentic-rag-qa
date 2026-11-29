"""面向技术文档的轻量查询拆解与候选合并。"""
import re
from typing import TypeVar

# 用 re.compile 预编译句末符号规则，供拆分多个问句。
SENTENCE_END = re.compile(r"[?？;；]")
# 用 re.compile 预编译分句边界，匹配逗号或连接代码标识符的连接词。
CLAUSE = re.compile(r"[，,]\s*|(?<=\))\s*(?:以及|和)\s*(?=[A-Za-z_])")
# 用 re.compile 识别缺少独立检索信息的短问句，例如只有「怎么用」。
BOILERPLATE = re.compile(r"^(?:这两|两者|二者)?(?:分别|各自|都)?(?:要)?(?:怎么|如何|怎样|用什么|应该怎么|应该分别用什么|各是什么|是什么).{0,10}$")
# 用 re.compile 收集「分别」等并列信号，帮助决定是否进一步拆分。
MULTIPLE = re.compile(r"分别|各自|同时|以及|再单独|还要|又要|既要|而\s|，而")
# 用 re.compile 识别分句开头的连接词，便于提取干净的子查询。
LEADING = re.compile(r"^(?:以及|另外|再单独|同时|又要|既要|还要|而)\s*")


# 根据问题里的库名或迁移术语推断检索范围，同时提到两库时允许跨库检索。
def project_scope(query: str) -> str | None:
    # 调用 casefold 统一大小写，便于匹配库名和技术术语。
    lower = query.casefold()
    fastapi = "fastapi" in lower
    pydantic = "pydantic" in lower
    if fastapi or pydantic:
        return ("fastapi" if fastapi else "pydantic") if fastapi != pydantic else None
    # 用 re.search 找到 Pydantic 相关的数据模型术语，再检查是否处于迁移语境。
    if re.search(r"\b(?:orm|basemodel|model_dump|model_validate)\b", lower) and (
            # 用 re.search 检查 v1 或 v2 版本标记，辅助判断问题是否属于 Pydantic 迁移。
            "迁移" in query or re.search(r"\bv[12]\b", lower)):
        return "pydantic"
    return None


# 用标点和并列信号把复合问题拆成两到三个子查询，让各问题分别获得候选。
def split_query(query: str) -> list[str]:
    """只从问题文本派生子查询，单问句保留原始输入。"""
    # 用 strip 清掉输入两端空白，方便后续按标点切分。
    query = query.strip()
    # 用 SENTENCE_END.split 拆问句，再用 strip 清理和跳过空片段。
    sentences = [s.strip() for s in SENTENCE_END.split(query) if s.strip()]
    # 用 BOILERPLATE.fullmatch 过滤只有泛用问法、缺少技术内容的句子。
    substantive = [s for s in sentences if not BOILERPLATE.fullmatch(s)]
    # 用 len 判断清理后是否已经得到多个独立问句。
    if len(substantive) > 1:
        # 用 len 把子查询数量限制在三条以内，问题更长时保留原始查询。
        return substantive if len(substantive) <= 3 else [query]
    # 同一问句里出现“分别”等信号时，保留有实质内容的分句。
    # 用 MULTIPLE.search 检查原问题是否出现并列意图，决定是否继续拆分。
    if MULTIPLE.search(query):
        # 用 CLAUSE.split 按分句边界切分，再用 strip 和 LEADING.sub 清掉空白及开头的连接词。
        clauses = [LEADING.sub("", part.strip()) for part in CLAUSE.split(
            substantive[0] if substantive else query
        )]
        # 用 len 和 BOILERPLATE.fullmatch 排除过短或没有独立信息的分句。
        clauses = [part for part in clauses if len(part) >= 8 and not BOILERPLATE.fullmatch(part)]
        # 用 len 保留由两到三个有效分句组成的拆分。
        if 2 <= len(clauses) <= 3:
            return clauses
        # 多个代码符号共同受后缀约束时，让每个符号保留版本与任务语境。
        # 用 re.finditer 查找带括号的代码标识符，再用 list 保存匹配及其位置。
        matches = list(re.finditer(r"[A-Za-z_]\w*\(\)", query))
        # 用 len 检查符号数量，再用 re.search 确认原问题要求分别处理。
        if 2 <= len(matches) <= 3 and re.search(r"分别|各自", query):
            # 用首尾匹配的 start 和 end 方法划出所有符号共用的前缀和后缀。
            prefix, suffix = query[:matches[0].start()], query[matches[-1].end():]
            # 用 group 取出每个符号的文本，分别拼回相同的版本与任务语境。
            return [f"{prefix}{match.group()}{suffix}" for match in matches]
    return [query]


# 用 TypeVar 表示候选编号可为整数或字符串，便于类型检查器推断输入和输出的元素类型一致。
Item = TypeVar("Item", int, str)


# 交替取各子查询排名中的候选，优先让不同问题各有证据，并滤掉重复片段。
def interleave(rankings: list[list[Item]], k: int) -> list[Item]:
    """轮流给各子问题留出席位，重复片段只取一次。"""
    # 用 set 记录已经保留的候选编号，便于快速查重。
    seen = set()
    merged = []
    # 用 len 和 max 算出最长候选列表的长度，再用 range 按排名位置逐轮遍历。
    for rank in range(max((len(ranking) for ranking in rankings), default=0)):
        for ranking in rankings:
            # 用 len 判断这一轮是否超过当前列表长度，同时跳过已经收录的候选。
            if rank >= len(ranking) or ranking[rank] in seen:
                continue
            item = ranking[rank]
            # 调用 add 把本轮选择的候选记为已见，防止其他子查询再加入它。
            seen.add(item)
            # 调用 append 保留本轮选出的候选，维持轮流取出的次序。
            merged.append(item)
            # 调用 len 检查合并列表是否已经满足需要的候选数量。
            if len(merged) == k:
                return merged
    return merged
