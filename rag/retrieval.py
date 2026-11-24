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
LEXEMES = re.compile(r"[A-Za-z0-9_]+|[\u3400-\u9fff]+")


def tokenize(text: str) -> list[str]:
    tokens = []
    for word in LEXEMES.findall(text):
        if word.isascii():
            parts = [part.lower() for part in word.split("_") if part]
            tokens.append(word.lower())
            tokens.extend(part for part in parts if part != word.lower())
        else:
            tokens.extend(word)
            tokens.extend(word[i:i + 2] for i in range(len(word) - 1))
    return tokens


class BM25:
    def __init__(self, documents: list[str]):
        self.postings = defaultdict(list)
        self.lengths = []
        for i, document in enumerate(documents):
            tokens = tokenize(document)
            self.lengths.append(len(tokens))
            for token, count in Counter(tokens).items():
                self.postings[token].append((i, count))
        self.mean_length = max(sum(self.lengths) / len(documents), 1)

    def rank(self, query: str) -> list[int]:
        scores = defaultdict(float)
        count = len(self.lengths)
        for word in set(tokenize(query)):
            postings = self.postings.get(word, ())
            idf = math.log1p((count - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, frequency in postings:
                norm = 0.25 + 0.75 * self.lengths[i] / self.mean_length
                scores[i] += idf * frequency * 2.5 / (frequency + 1.5 * norm)
        return sorted(scores, key=lambda i: (-scores[i], i))


def fuse(*rankings: list[int], weights: tuple[float, ...] | None = None) -> list[int]:
    scores = defaultdict(float)
    for ranking, weight in zip(rankings, weights or (1.0,) * len(rankings), strict=True):
        for rank, i in enumerate(ranking, start=1):
            scores[i] += weight / (60 + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


class Models:
    def __init__(self, name: str = EMBEDDING, reranker: str = RERANKER):
        self.name = name
        self.reranker = reranker
        self.revision = M3_REVISION if name == "BAAI/bge-m3" else None

    @cached_property
    def encoder(self):
        from sentence_transformers import SentenceTransformer
        import torch
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        source = (str(LOCAL_M3) if self.revision and (LOCAL_M3 / "pytorch_model.bin").is_file()
                  else self.name)
        encoder = SentenceTransformer(source, revision=self.revision, device="cpu",
                                      trust_remote_code=False)
        encoder.max_seq_length = 512
        return encoder

    @cached_property
    def cross_encoder(self):
        from sentence_transformers import CrossEncoder
        return CrossEncoder(self.reranker, device="cpu", max_length=512)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 16,
                                   batch_size=8, convert_to_numpy=True)

    def rerank(self, query: str, documents: list[str]) -> np.ndarray:
        return self.cross_encoder.predict([(query, document) for document in documents],
                                          show_progress_bar=False)


class Index:
    def __init__(self, models: Models | None = None, chunks: list[Chunk] | None = None,
                 cache=CACHE, rebuild: bool = False):
        self.chunks = chunks if chunks is not None else load_corpus()
        self.models = models or Models()
        self.ids = {chunk.id: chunk for chunk in self.chunks}
        self.texts = [f"{c.project} {c.heading}\n{c.text}" for c in self.chunks]
        self.bm25 = BM25(self.texts)
        model_id = f"{self.models.name}:{self.models.revision}:512"
        fingerprint = hashlib.sha256((model_id + "\n" + "\n".join(
            f"{c.id}\n{text}" for c, text in zip(self.chunks, self.texts)
        )).encode()).hexdigest()[:24]
        target = cache / f"vectors-{fingerprint}.npy"
        if target.is_file() and not rebuild:
            vectors = np.load(target, allow_pickle=False)
        else:
            vectors = np.ascontiguousarray(self.models.encode(self.texts), dtype=np.float32)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
                np.save(temporary, vectors, allow_pickle=False)
            tmp = Path(temporary.name)
            try:
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
        self.faiss = faiss.IndexFlatIP(vectors.shape[1])
        self.faiss.add(vectors)

    def search(self, query: str, k: int = 5, mode: str = "hybrid",
               project: str | None = None) -> list[Chunk]:
        if not query.strip() or not 1 <= k <= 20 or mode not in MODES:
            raise ValueError("查询不能为空，k 取 1–20，检索方式取 vector/hybrid/rerank/weighted。")
        vector = np.ascontiguousarray(self.models.encode([query]), dtype=np.float32)
        _, indices = self.faiss.search(vector, len(self.chunks) if project else min(40, len(self.chunks)))
        dense = [int(i) for i in indices[0] if i >= 0 and
                 (project is None or self.chunks[i].project == project)][:40]
        if mode == "vector":
            return [self.chunks[i] for i in dense[:k]]
        sparse = [i for i in self.bm25.rank(query)
                  if project is None or self.chunks[i].project == project][:40]
        weights = (1.0, 0.25) if mode == "weighted" else None
        candidates = fuse(dense, sparse, weights=weights)
        if mode == "rerank" and candidates:
            candidates = candidates[:max(12, k)]
            scores = self.models.rerank(query, [self.texts[i] for i in candidates])
            candidates = [candidates[i] for i in np.argsort(-np.asarray(scores), kind="stable")]
        return [self.chunks[i] for i in candidates[:k]]

    def read(self, chunk_id: str) -> dict:
        if chunk_id not in self.ids:
            raise ValueError("片段 ID 不在当前文档快照里。")
        return asdict(self.ids[chunk_id])
