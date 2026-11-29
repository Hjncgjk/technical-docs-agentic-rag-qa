"""把锁定的官方文档和示例源码切成可定位的证据片段。"""
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from settings import ROOT

CORPUS = ROOT / "corpus"
# 用 re.compile 识别 Markdown 标题，从井号数量判断层级。
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# 用 re.compile 识别反引号或波浪线围栏，方便跳过代码块内部的标题符号。
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
# 用 re.compile 识别原站点的文件引入指令，避免把模板标记作为证据。
INCLUDE = re.compile(r"^\s*\{!>?.+?!\}\s*$")


# 用 dataclass 声明不可变的片段对象，统一正文、版本及来源位置。
@dataclass(frozen=True)
class Chunk:
    id: str
    project: str
    version: str
    path: str
    heading: str
    start: int
    end: int
    url: str
    text: str

    # 将证据片段转成检索候选摘要，包含来源定位和正文预览。
    def summary(self) -> dict:
        # 候选只带预览。Agent 用 read_chunk 获取完整片段。
        # 调用 asdict 把片段字段转成字典，便于修改后通过工具返回。
        item = asdict(self)
        # 用 pop 移出全文，截取前 240 个字符作为候选预览。
        item["preview"] = item.pop("text")[:240]
        return item


# 按标题路径切出各节，返回标题以及在原文件中的起止行索引。
def sections(lines: list[str], filename: str):
    """沿 Markdown 标题切段，代码块内部的井号保留为代码。"""
    # 用 endswith 识别 Python 文件。源码示例整体视为一节。
    if filename.endswith(".py"):
        # 用 Path.stem 取文件名作节标题，用 len 取行数作为节的右边界。
        yield Path(filename).stem, 0, len(lines)
        return
    stack = []
    start = 0
    fence = ""
    # 用 enumerate 同时拿到行索引和原文，保留后续引用需要的行号。
    for i, line in enumerate(lines):
        # 用围栏正则的 match 检查本行是否处于代码块边界。
        mark = FENCE.match(line)
        if mark:
            # 用 group 取出实际的围栏符号，后面用它匹配同类型的闭合标记。
            run = mark.group(1)
            if not fence:
                fence = run
            # 用 len 比较围栏长度，只有同类型且足够长的标记会关闭代码块。
            elif run[0] == fence[0] and len(run) >= len(fence):
                fence = ""
            continue
        # 在代码块外用标题正则的 match 识别 Markdown 标题。
        heading = HEADING.match(line) if not fence else None
        if heading:
            if i > start:
                # 用 join 组合父子标题。当前没有标题路径时用 Path.stem 取文件名。
                yield " / ".join(label for _, label in stack) or Path(filename).stem, start, i
            # 用 group 分别取井号和标题正文，再用 len 算出当前标题层级。
            depth, label = len(heading.group(1)), heading.group(2)
            while stack and stack[-1][0] >= depth:
                # 用 pop 移除与当前标题同级或更深的旧标题，保留父级路径。
                stack.pop()
            # 用 re.sub 清理标题中的 HTML 标签，再用 strip 去掉多余空白，用 append 加入标题栈。
            stack.append((depth, re.sub(r"<[^>]+>", "", label).strip()))
            start = i
    # 用 len 判断文件末尾还有没有未输出的行。
    if start < len(lines):
        # 用 join 生成最后一节的标题路径，必要时用 Path.stem 回退到文件名，用 len 取文件末尾。
        yield " / ".join(label for _, label in stack) or Path(filename).stem, start, len(lines)


# 按字符预算把一节拆成连续行区间，重叠几行以保留相邻上下文。
def windows(lines: list[str], start: int, end: int, size_limit: int = 1900):
    """控制上下文长度，在换行边界切块并保留少量重叠。"""
    while start < end:
        stop = start
        size = 0
        # 用 len 计算下一行加入后的长度。每个窗口至少接收一行，保证循环可以推进。
        while stop < end and (stop == start or size + len(lines[stop]) <= size_limit):
            # 用 len 统计这一行的字符数，再给拼接时的换行留一个字符。
            size += len(lines[stop]) + 1
            stop += 1
        yield start, stop
        if stop == end:
            return
        # 用 max 保留至多三行的重叠，同时保证下一窗口至少往后移动一行。
        start = max(start + 1, stop - 3)


# 按清单校验官方快照，再分节、分块并记录每段证据在上游的定位。
def load_corpus(directory: Path = CORPUS, *, size_limit: int = 1900, splitter=None) -> list[Chunk]:
    # 用 read_text 从磁盘读取 UTF-8 清单，再用 json.loads 解析快照路径、版本和校验值。
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    chunks = []
    for item in manifest:
        path = item["path"]
        file = directory / "snapshots" / item["project"] / path
        # Git checkout 可改变行尾。按上游 LF 对照快照 blob。
        # 用 read_bytes 读取原始字节，再用 replace 统一换行，以原样核对 Git blob 内容。
        data = file.read_bytes().replace(b"\r\n", b"\n")
        # 用 len 算字节数并用 encode 生成 Git blob 头，再用 sha1 和 hexdigest 算出清单需要的校验值。
        git_blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if git_blob != item["blob"]:
            # 发现快照不匹配时抛出 ValueError，避免引用与标记版本不一致的文档。
            raise ValueError(f"语料快照内容不对应清单中的 blob: {file}")
        if path == "LICENSE":
            continue
        # 用 decode 解码 UTF-8，再用 splitlines 保留按原文件排列的行序列。
        lines = data.decode("utf-8").splitlines()
        # 调用 sections 按标题划分当前文件，拿到每节标题和在文件中的边界。
        for heading, first, last in sections(lines, path):
            # 用 endswith 识别源码。非源码有自定义 splitter 时调用它，否则在下一行使用默认切块。
            spans = (splitter(lines, first, last) if splitter and not path.endswith(".py")
                     # 用 windows 按字符预算在原始行的边界切块，保留可引用的起止位置。
                     else windows(lines, first, last, size_limit))
            for start, end in spans:
                # 用 INCLUDE.match 过滤站点指令，用 join 拼成正文，再用 strip 去掉片段两端空白。
                text = "\n".join(line for line in lines[start:end] if not INCLUDE.match(line)).strip()
                # 用 startswith 识别片段是否以标题开头，再过滤空片段或仅有标题的一行。
                if not text or text.startswith("#") and "\n" not in text:
                    continue
                key = f"{item['blob']}:{start + 1}:{end}"
                # 用 Chunk 封装证据正文、版本及上游行号链接，再用 append 保存到结果列表。
                chunks.append(Chunk(
                    # 用 encode、sha256 和 hexdigest 把快照及行边界编码成 16 个十六进制字符的片段 ID。
                    hashlib.sha256(key.encode()).hexdigest()[:16],
                    item["project"], item["version"], path, heading, start + 1, end,
                    f"{item['url']}#L{start + 1}-L{end}", text,
                ))
    if not chunks:
        # 没有可索引的片段时抛出 ValueError，让建库流程提前停止。
        raise ValueError("文档快照没有可检索片段。")
    return chunks
