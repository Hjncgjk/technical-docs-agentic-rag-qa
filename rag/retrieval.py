"""BGE-M3 与 BM25 双路召回，使用 RRF 合并排名。"""
import hashlib
import math
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import cached_property
from pathlib import Path

import faiss
import numpy as np

from settings import CACHE, EMBEDDING, LOCAL_M3, M3_REVISION, RERANKER
from .corpus import Chunk, load_corpus

MODES = ("vector", "hybrid", "rerank", "weighted")
# 用 re.compile 预编译分词规则，分别匹配英文标识符和连续汉字。
LEXEMES = re.compile(r"[A-Za-z0-9_]+|[\u3400-\u9fff]+")


# 为 BM25 生成用于匹配的词项，兼顾英文技术标识符和中文查询。
def tokenize(text: str) -> list[str]:
    tokens = []
    # 用正则对象的 findall 找出全部匹配项，跳过空格和标点。
    for word in LEXEMES.findall(text):
        # 用 isascii 区分英文标识符和连续汉字，分别执行两套切分规则。
        if word.isascii():
            # 先用 split 拆开下划线，再用 lower 统一大小写，让函数名的各部分也能命中。
            parts = [part.lower() for part in word.split("_") if part]
            # 用 lower 统一整个标识符的大小写，再用 append 加入词项列表。
            tokens.append(word.lower())
            # 用 extend 补充拆出的各部分，用 lower 比较并跳过与整个标识符重复的部分。
            tokens.extend(part for part in parts if part != word.lower())
        else:
            # 对连续汉字调用 extend，把每个字单独加入词项列表。
            tokens.extend(word)
            # 用 len 和 range 枚举相邻双字的起点，再用 extend 把它们一起加入词项列表。
            tokens.extend(word[i:i + 2] for i in range(len(word) - 1))
    return tokens


class BM25:
    # 为一批证据文本建立 BM25 倒排索引，并统计每段文本的词项数。
    def __init__(self, documents: list[str]):
        # 用 defaultdict 为第一次出现的词项自动创建空列表，供后面追加倒排记录。
        self.postings = defaultdict(list)
        self.lengths = []
        # 用 enumerate 给每段文本编号，这个编号对应片段在索引里的位置。
        for i, document in enumerate(documents):
            # 调用 tokenize 拆出这一段的词项，供统计词频和文档长度使用。
            tokens = tokenize(document)
            # 用 len 统计词项数，再用 append 保存当前文档长度，供打分时归一化。
            self.lengths.append(len(tokens))
            # 用 Counter 统计每个词项在本段的出现次数，再用 items 逐个取出词项和词频。
            for token, count in Counter(tokens).items():
                # 用 append 记录这个词项出现在哪篇文档以及出现了几次。
                self.postings[token].append((i, count))
        # 用 sum 和 len 计算平均文档长度，再用 max 将平均长度下限设为 1，供后续除法使用。
        self.mean_length = max(sum(self.lengths) / len(documents), 1)

    # 根据查询中的词项计算 BM25 分数，返回命中的片段编号排序。
    def rank(self, query: str) -> list[int]:
        # 用 defaultdict 为有命中的文档提供从 0 开始的分数。
        scores = defaultdict(float)
        # 用 len 取语料的文档总数，作为计算逆文档频率的输入。
        count = len(self.lengths)
        # 调用 tokenize 切分查询，再用 set 去重，让每个查询词只参与一次打分。
        for word in set(tokenize(query)):
            # 用 get 从倒排表找出命中文档，查询词未出现时使用空记录。
            postings = self.postings.get(word, ())
            # 用 len 取包含该词的文档数，再用 math.log1p 计算逆文档频率（IDF）。
            idf = math.log1p((count - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, frequency in postings:
                norm = 0.25 + 0.75 * self.lengths[i] / self.mean_length
                scores[i] += idf * frequency * 2.5 / (frequency + 1.5 * norm)
        # 用 sorted 按分数从高到低排列片段，同分时按片段编号排序。
        return sorted(scores, key=lambda i: (-scores[i], i))


# 用倒数排名融合（RRF）合并多路检索结果，支持给不同来源设置权重。
def fuse(*rankings: list[int], weights: tuple[float, ...] | None = None) -> list[int]:
    # 用 defaultdict 初始化每个候选的融合分数，便于累加多路贡献。
    scores = defaultdict(float)
    # 用 len 生成默认等权配置。zip 把各路排名和权重配对，strict 检查数量一致。
    for ranking, weight in zip(rankings, weights or (1.0,) * len(rankings), strict=True):
        # 用 enumerate 生成从 1 开始的排名，供下面按名次累加倒数分数。
        for rank, i in enumerate(ranking, start=1):
            scores[i] += weight / (60 + rank)
    # 用 sorted 按融合分数从高到低排列候选，同分时按片段编号排列。
    return sorted(scores, key=lambda i: (-scores[i], i))


class Models:
    # 保存向量模型和重排器配置，并为默认 BGE-M3 锁定模型版本。
    def __init__(self, name: str = EMBEDDING, reranker: str = RERANKER):
        self.name = name
        self.reranker = reranker
        self.revision = M3_REVISION if name == "BAAI/bge-m3" else None

    # 用 cached_property 在第一次编码时加载向量模型，后续查询复用同一个实例。
    @cached_property
    def encoder(self):
        from sentence_transformers import SentenceTransformer
        import torch
        # 用 get_num_threads 读取当前 CPU 线程数，再用 min 和 set_num_threads 把并行线程控制在 4 个以内。
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        # 用 is_file 检查本地权重文件。优先用 str 转出的本地路径，否则用模型名加载。
        source = (str(LOCAL_M3) if self.revision and (LOCAL_M3 / "pytorch_model.bin").is_file()
                  else self.name)
        # 用 SentenceTransformer 加载 CPU 版向量编码器，默认 BGE-M3 使用上面锁定的版本。
        encoder = SentenceTransformer(source, revision=self.revision, device="cpu",
                                      trust_remote_code=False)
        encoder.max_seq_length = 512
        return encoder

    # 用 cached_property 延迟初始化重排模型，第一次进入重排模式后复用该实例。
    @cached_property
    def cross_encoder(self):
        from sentence_transformers import CrossEncoder
        # 用 CrossEncoder 加载 CPU 重排器，同一次打分联合读取查询和候选文本。
        return CrossEncoder(self.reranker, device="cpu", max_length=512)

    # 把一批文本编码成归一化的 NumPy 向量矩阵，供 FAISS 建库与查询共用。
    def encode(self, texts: list[str]) -> np.ndarray:
        # 调用编码器的 encode 批量生成归一化向量。用 len 判断文本较多时是否显示进度。
        return self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 16,
                                   batch_size=8, convert_to_numpy=True)

    # 对每个查询与候选片段的组合打分，给检索流程提供重排名次。
    def rerank(self, query: str, documents: list[str]) -> np.ndarray:
        # 把同一查询与候选逐个组对，再调用 CrossEncoder.predict 返回各对的相关度分数。
        return self.cross_encoder.predict([(query, document) for document in documents],
                                          show_progress_bar=False)


class Index:
    # 载入语料，建立 BM25 索引并准备 FAISS 向量索引，已有向量缓存时直接重用。
    def __init__(self, models: Models | None = None, chunks: list[Chunk] | None = None,
                 cache=CACHE, rebuild: bool = False):
        # 传入 chunks 时直接使用它，否则调用 load_corpus 读取默认文档快照。
        self.chunks = chunks if chunks is not None else load_corpus()
        # 没有传入可复用的模型对象时，调用 Models 创建默认配置的模型封装。
        self.models = models or Models()
        self.ids = {chunk.id: chunk for chunk in self.chunks}
        self.texts = [f"{c.project} {c.heading}\n{c.text}" for c in self.chunks]
        # 调用 BM25 为片段的项目名、标题和正文建立关键词索引。
        self.bm25 = BM25(self.texts)
        model_id = f"{self.models.name}:{self.models.revision}:512"
        # 用 join 拼好模型信息与语料片段，再通过 encode、sha256 和 hexdigest 得到向量缓存指纹。
        fingerprint = hashlib.sha256((model_id + "\n" + "\n".join(
            # 用 zip 将片段与对应的检索文本配对，确保文本变化会反映到指纹中。
            f"{c.id}\n{text}" for c, text in zip(self.chunks, self.texts)
        )).encode()).hexdigest()[:24]
        target = cache / f"vectors-{fingerprint}.npy"
        # 用 is_file 确认对应的向量缓存存在，再检查调用方是否要求重建。
        if target.is_file() and not rebuild:
            # 用 np.load 读入缓存中的向量矩阵，供下面的 FAISS 索引使用。
            vectors = np.load(target, allow_pickle=False)
        else:
            # 调用 Models.encode 重新向量化全文，再用 np.ascontiguousarray 转成 FAISS 需要的连续 float32 矩阵。
            vectors = np.ascontiguousarray(self.models.encode(self.texts), dtype=np.float32)
            # 调用 mkdir 确保缓存目录存在，便于首次构建时写入文件。
            target.parent.mkdir(parents=True, exist_ok=True)
            # 用 NamedTemporaryFile 在目标目录创建临时文件，写完后再替换正式缓存。
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
                # 用 np.save 把向量保存为可重新加载的 NumPy 文件。
                np.save(temporary, vectors, allow_pickle=False)
            # 用 Path 包装临时文件名，便于下面通过路径对象替换和清理文件。
            tmp = Path(temporary.name)
            try:
                # 用 replace 把完整写好的文件替换到目标缓存路径，避免读取半写入的文件。
                tmp.replace(target)
            finally:
                # 用 unlink 清理可能遗留的临时文件，文件已被移动时也能正常退出。
                tmp.unlink(missing_ok=True)
        # 用向量维度创建 FAISS 的 IndexFlatIP 内积索引。向量已归一化，因此内积可用于余弦相似度排序。
        self.faiss = faiss.IndexFlatIP(vectors.shape[1])
        # 用索引的 add 写入所有片段向量，后续查询可以根据向量位置找到原片段。
        self.faiss.add(vectors)

    # 在指定项目范围内检索文档，根据模式选择纯向量、混合排序或重排。
    def search(self, query: str, k: int = 5, mode: str = "hybrid",
               project: str | None = None) -> list[Chunk]:
        # 先用 strip 判断查询是否只有空白，再校验返回条数和检索模式。
        if not query.strip() or not 1 <= k <= 20 or mode not in MODES:
            # 抛出 ValueError，把参数错误交给上层报告给调用方。
            raise ValueError("查询不能为空，k 取 1–20，检索方式取 vector/hybrid/rerank/weighted。")
        # 用 Models.encode 对一个查询编码，再用 np.ascontiguousarray 转成 FAISS 输入格式。
        vector = np.ascontiguousarray(self.models.encode([query]), dtype=np.float32)
        # 用 FAISS.search 找向量近邻。用 len 取片段数，未限定项目时用 min 将初选限制在 40 条以内。
        _, indices = self.faiss.search(vector, len(self.chunks) if project else min(40, len(self.chunks)))
        # 用 int 将 FAISS 返回的 NumPy 编号转为 Python 整数，按项目过滤后保留最多 40 条。
        dense = [int(i) for i in indices[0] if i >= 0 and
                 (project is None or self.chunks[i].project == project)][:40]
        if mode == "vector":
            return [self.chunks[i] for i in dense[:k]]
        # 用 BM25.rank 获取关键词候选，再按同样的项目范围过滤并保留前 40 条。
        sparse = [i for i in self.bm25.rank(query)
                  if project is None or self.chunks[i].project == project][:40]
        # 偏重向量的模式给两路设置 1.0 和 0.25 的权重，其余混合路径使用默认等权。
        weights = (1.0, 0.25) if mode == "weighted" else None
        # 调用 fuse 把向量排名和关键词排名合并为一条候选列表。
        candidates = fuse(dense, sparse, weights=weights)
        if mode == "rerank" and candidates:
            # 用 max 将精排候选的数量上限设为 12 和 k 中的较大值。
            candidates = candidates[:max(12, k)]
            # 调用 Models.rerank 对 RRF 排名前列的候选重新打相关度分数。
            scores = self.models.rerank(query, [self.texts[i] for i in candidates])
            # 用 np.asarray 把分数转成数组，再用 np.argsort 稳定地按降序排列候选位置。
            candidates = [candidates[i] for i in np.argsort(-np.asarray(scores), kind="stable")]
        return [self.chunks[i] for i in candidates[:k]]

    # 根据片段 ID 读取完整的证据和来源信息，供 MCP 的 read_chunk 工具返回。
    def read(self, chunk_id: str) -> dict:
        if chunk_id not in self.ids:
            # 抛出 ValueError，让调用方知道这个 ID 无法在当前快照中解析。
            raise ValueError("片段 ID 不在当前文档快照里。")
        # 用 asdict 把 Chunk 转为字典，便于上层传输正文和元数据。
        return asdict(self.ids[chunk_id])
