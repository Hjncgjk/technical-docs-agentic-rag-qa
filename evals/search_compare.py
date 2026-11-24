"""在固定语料与证据标注下比较 C12 的检索策略。"""
import argparse
import json
from dataclasses import dataclass
from statistics import mean

import numpy as np

from evals.evaluate import groups, measure_hits, questions, save
from rag.corpus import load_corpus, windows
from rag.planning import interleave, project_scope, split_query
from rag.retrieval import Index, Models, fuse
from settings import CACHE, ROOT


@dataclass(frozen=True)
class Variant:
    name: str
    sparse: float = 0
    split: bool = False
    scope: bool = False
    planned: bool = False
    original: bool = False


VARIANTS = (
    Variant("vector"),
    Variant("rrf-equal", sparse=1),
    Variant("rrf-dense", sparse=0.25),
    Variant("project-scope", scope=True),
    Variant("split", split=True),
    Variant("split-scope", split=True, scope=True),
    Variant("split-scope-rrf", sparse=0.25, split=True, scope=True),
)

MODEL_VARIANTS = (
    Variant("english-plan", scope=True, planned=True),
    Variant("english-plan-rrf", sparse=0.25, scope=True, planned=True),
    Variant("english-plan-plus-original", scope=True, planned=True, original=True),
)


def semantic_windows(models):
    """在长小节末端附近优先选择语义跨度最大的段落边界。"""
    def split(lines, first, last):
        text = "\n".join(lines[first:last])
        if len(text) <= 1900:
            yield first, last
            return
        boundaries = [first] + [i for i in range(first + 1, last)
                                if lines[i].strip() and not lines[i - 1].strip()] + [last]
        if len(boundaries) < 3:
            yield from windows(lines, first, last)
            return
        vectors = models.encode(["\n".join(lines[a:b]) for a, b in zip(boundaries, boundaries[1:])])
        similarity = {i: float(a @ b) for i, a, b in zip(boundaries[1:-1], vectors, vectors[1:])}
        while first < last:
            _, stop = next(windows(lines, first, last))
            if stop == last:
                yield first, last
                return
            nearby = [i for i in similarity if first + 3 < i <= stop and
                      len("\n".join(lines[first:i])) >= 950]
            stop = min(nearby, key=similarity.get) if nearby else stop
            yield first, stop
            first = max(first + 1, stop - 3)
    return split


class CompareIndex:
    """批量计算问题向量，每个变体共享同一套向量和词法候选。"""
    def __init__(self, index, queries, plans):
        self.index = index
        self.plans = plans
        _, dense = index.faiss.search(np.ascontiguousarray(list(queries.values()), dtype=np.float32),
                                      len(index.chunks))
        self.dense = dict(zip(queries, dense.tolist()))
        self.sparse = {query: index.bm25.rank(query) for query in queries}

    def rank(self, query, variant, scope):
        def top(ranking):
            return [i for i in ranking if not scope or self.index.chunks[i].project == scope][:40]
        dense = top(self.dense[query])
        if not variant.sparse:
            return dense
        lexical = top(self.sparse[query])
        return fuse(dense, lexical, weights=(1, variant.sparse))

    def search(self, item, variant, k=5):
        question = item["question"]
        plan = self.plans.get(item["id"], {}).get("queries", ()) if variant.planned else ()
        if plan:
            queries = [(row["query"], row["project"]) for row in plan]
            if variant.original:
                queries.append((question, None))
        else:
            parts = split_query(question) if variant.split else [question]
            queries = [(q, project_scope(q) if variant.scope else None) for q in parts]
        rankings = [self.rank(query, variant, scope) for query, scope in queries]
        return [self.index.chunks[i].id for i in interleave(rankings, k)]


def score(index, data, variant):
    rows = []
    for question in data:
        expected = groups(question, index.index.chunks)
        top = index.search(question, variant)
        eligible = set.union(*expected)
        rows.append({"id": question["id"], "required": len(expected), "ids": top,
                     "precision": sum(chunk in eligible for chunk in top) / 5,
                     **measure_hits(expected, top)})
    multi = [r for r in rows if r["required"] > 1]
    return {"n": len(rows), "recall": mean(r["recall"] for r in rows),
            "precision": mean(r["precision"] for r in rows), "hit": mean(r["hit"] for r in rows),
            "full": sum(r["all"] for r in rows), "multi_n": len(multi),
            "multi_full": sum(r["all"] for r in multi), "details": rows}


def summarize(row):
    return {key: round(value, 4) if isinstance(value, float) else value
            for key, value in row.items() if key != "details"}


def all_query_texts(data):
    return [part for q in data for part in [q["question"], *split_query(q["question"])]]


def main():
    parser = argparse.ArgumentParser(description="C12 retrieval ablations")
    parser.add_argument("--smaller-chunks", action="store_true")
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--plans", action="store_true")
    parser.add_argument("--challenge", action="store_true")
    parser.add_argument("--choose", help="Challenge variant locked on development data")
    args = parser.parse_args()
    models = Models()
    data = [q for q in questions() if q["evidence"]]
    dev = [q for q in data if q["split"] == "dev"]
    holdout = [q for q in data if q["split"] == "holdout"]
    subset = {"dev": dev, "holdout": holdout}
    challenge = []
    if args.challenge:
        if not args.choose:
            parser.error("--challenge requires --choose")
        challenge = [q for q in json.loads((ROOT / "evals/challenge.json").read_text(encoding="utf-8"))
                     if q["evidence"]]
    plans = {}
    if args.plans:
        for split in [*subset, *(["challenge"] if challenge else [])]:
            plans.update(json.loads((CACHE / f"plans-{split}.json").read_text(encoding="utf-8")))
    queries = list(dict.fromkeys(all_query_texts(dev + holdout + challenge) + [
        row["query"] for value in plans.values() for row in value.get("queries", ())
    ]))
    embeddings = dict(zip(queries, models.encode(queries)))
    output = {}
    sizes = [("1900", 1900, None)]
    if args.smaller_chunks:
        sizes.append(("1200", 1200, None))
    if args.semantic:
        sizes.append(("semantic", 1900, semantic_windows(models)))
    variants = (*VARIANTS, *MODEL_VARIANTS) if args.plans else VARIANTS
    for label, size, splitter in sizes:
        chunks = load_corpus(size_limit=size, splitter=splitter)
        index = CompareIndex(Index(models=models, chunks=chunks), embeddings, plans)
        for variant in variants:
            name = f"{label}-{variant.name}"
            try:
                output[name] = {key: score(index, data, variant) for key, data in subset.items()}
                if challenge and name in ("1900-vector", args.choose):
                    output[name]["challenge"] = score(index, challenge, variant)
            except ValueError as error:
                print(name, str(error), flush=True)
                continue
            print(name, {key: summarize(value) for key, value in output[name].items()}, flush=True)
    print(save("optimization-locked.json" if challenge else "optimization.json", output))


if __name__ == "__main__":
    main()
