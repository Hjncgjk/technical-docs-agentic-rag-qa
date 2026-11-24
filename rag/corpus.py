"""把锁定的官方文档和示例源码切成可定位的证据片段。"""
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from settings import ROOT

CORPUS = ROOT / "corpus"
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
INCLUDE = re.compile(r"^\s*\{!>?.+?!\}\s*$")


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

    def summary(self) -> dict:
        # 候选只带预览。Agent 用 read_chunk 获取完整片段。
        item = asdict(self)
        item["preview"] = item.pop("text")[:240]
        return item


def sections(lines: list[str], filename: str):
    """沿 Markdown 标题切段，代码块内部的井号保留为代码。"""
    if filename.endswith(".py"):
        yield Path(filename).stem, 0, len(lines)
        return
    stack = []
    start = 0
    fence = ""
    for i, line in enumerate(lines):
        mark = FENCE.match(line)
        if mark:
            run = mark.group(1)
            if not fence:
                fence = run
            elif run[0] == fence[0] and len(run) >= len(fence):
                fence = ""
            continue
        heading = HEADING.match(line) if not fence else None
        if heading:
            if i > start:
                yield " / ".join(label for _, label in stack) or Path(filename).stem, start, i
            depth, label = len(heading.group(1)), heading.group(2)
            while stack and stack[-1][0] >= depth:
                stack.pop()
            stack.append((depth, re.sub(r"<[^>]+>", "", label).strip()))
            start = i
    if start < len(lines):
        yield " / ".join(label for _, label in stack) or Path(filename).stem, start, len(lines)


def windows(lines: list[str], start: int, end: int, size_limit: int = 1900):
    """控制上下文长度，在换行边界切块并保留少量重叠。"""
    while start < end:
        stop = start
        size = 0
        while stop < end and (stop == start or size + len(lines[stop]) <= size_limit):
            size += len(lines[stop]) + 1
            stop += 1
        yield start, stop
        if stop == end:
            return
        start = max(start + 1, stop - 3)


def load_corpus(directory: Path = CORPUS, *, size_limit: int = 1900, splitter=None) -> list[Chunk]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    chunks = []
    for item in manifest:
        path = item["path"]
        file = directory / "snapshots" / item["project"] / path
        # Git checkout 可改变行尾。按上游 LF 对照快照 blob。
        data = file.read_bytes().replace(b"\r\n", b"\n")
        git_blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if git_blob != item["blob"]:
            raise ValueError(f"语料快照内容不对应清单中的 blob: {file}")
        if path == "LICENSE":
            continue
        lines = data.decode("utf-8").splitlines()
        for heading, first, last in sections(lines, path):
            spans = (splitter(lines, first, last) if splitter and not path.endswith(".py")
                     else windows(lines, first, last, size_limit))
            for start, end in spans:
                text = "\n".join(line for line in lines[start:end] if not INCLUDE.match(line)).strip()
                if not text or text.startswith("#") and "\n" not in text:
                    continue
                key = f"{item['blob']}:{start + 1}:{end}"
                chunks.append(Chunk(
                    hashlib.sha256(key.encode()).hexdigest()[:16],
                    item["project"], item["version"], path, heading, start + 1, end,
                    f"{item['url']}#L{start + 1}-L{end}", text,
                ))
    if not chunks:
        raise ValueError("文档快照没有可检索片段。")
    return chunks
