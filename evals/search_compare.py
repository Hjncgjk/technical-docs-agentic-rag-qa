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


# 用 dataclass 生成配置的构造等方法，frozen=True 使同一实验方案的开关保持固定。
@dataclass(frozen=True)
class Variant:
    name: str
    sparse: float = 0
    split: bool = False
    scope: bool = False
    planned: bool = False
    original: bool = False


VARIANTS = (
    # 创建纯向量基线，只启用稠密排序。
    Variant("vector"),
    # 创建等权 RRF 对照，BM25 权重与稠密权重都是 1。
    Variant("rrf-equal", sparse=1),
    # 创建向量优先的 RRF 对照，BM25 权重降为 0.25。
    Variant("rrf-dense", sparse=0.25),
    # 构造只增加项目范围过滤的对照，单独观察过滤的影响。
    Variant("project-scope", scope=True),
    # 构造只使用规则拆分问题的对照。
    Variant("split", split=True),
    # 构造同时启用规则拆题和项目过滤的对照。
    Variant("split-scope", split=True, scope=True),
    # 在拆题和项目过滤基础上加权融合 BM25，比较额外候选来源的效果。
    Variant("split-scope-rrf", sparse=0.25, split=True, scope=True),
)

MODEL_VARIANTS = (
    # 创建使用缓存英文查询计划的纯向量对照。
    Variant("english-plan", scope=True, planned=True),
    # 创建使用英文计划和加权 RRF 的对照。
    Variant("english-plan-rrf", sparse=0.25, scope=True, planned=True),
    # 创建在英文计划之外也检索原始中文问题的对照。
    Variant("english-plan-plus-original", scope=True, planned=True, original=True),
)


# 构造一个可传给 load_corpus 的语义分块函数，内部复用当前嵌入模型。
def semantic_windows(models):
    """在长小节末端附近优先选择语义跨度最大的段落边界。"""
    # 按小节的行范围切出片段，优先用合适长度范围内的段落语义边界。
    def split(lines, first, last):
        # 用 join 还原小节原文，便于按照字符数判断要不要继续分块。
        text = "\n".join(lines[first:last])
        # 用 len 检查小节字符数，短节可直接作为一个片段。
        if len(text) <= 1900:
            yield first, last
            return
        # range 遍历小节内部行号，并保留首尾作为候选边界。
        boundaries = [first] + [i for i in range(first + 1, last)
                                # 对当前行和前一行调用 strip，用「当前行有内容且前一行空白」定位新段落。
                                if lines[i].strip() and not lines[i - 1].strip()] + [last]
        # 用 len 确认存在内部段落边界，至少有三个边界才能形成相邻两段。
        if len(boundaries) < 3:
            # 调用原有 windows 退回固定长度切分，保证少段落的小节也可分块。
            yield from windows(lines, first, last)
            return
        # zip 配对相邻边界，join 合成各段文本，由 models.encode 批量生成归一化向量。
        vectors = models.encode(["\n".join(lines[a:b]) for a, b in zip(boundaries, boundaries[1:])])
        # zip 将内部分界和相邻向量对齐，点积计算相似度，float 把结果转成 Python 数值。
        similarity = {i: float(a @ b) for i, a, b in zip(boundaries[1:-1], vectors, vectors[1:])}
        while first < last:
            # windows 给出固定长度窗口生成器，next 取得当前窗口的末尾作为搜索上限。
            _, stop = next(windows(lines, first, last))
            if stop == last:
                yield first, last
                return
            # 在固定窗口内筛可选边界，同时要求和起点有足够距离，避免生成过短片段。
            nearby = [i for i in similarity if first + 3 < i <= stop and
                      # join 合成边界前的文本，len 核对片段至少有 950 个字符。
                      len("\n".join(lines[first:i])) >= 950]
            # min 用 similarity.get 找到相邻段落最不相似的边界，优先在语义变化处截断。
            stop = min(nearby, key=similarity.get) if nearby else stop
            yield first, stop
            # 用 max 向前推进起点，能重叠时保留三行，同时保证循环会结束。
            first = max(first + 1, stop - 3)
    return split


class CompareIndex:
    """批量计算问题向量，每个变体共享同一套向量和词法候选。"""
    # 预先计算所有查询的稠密和 BM25 排名，让不同实验方案共享同一批基础候选。
    def __init__(self, index, queries, plans):
        self.index = index
        self.plans = plans
        # 把查询向量用 values 和 list 取出并转成连续的 float32 矩阵，交给 FAISS 的 search 一次查询。
        _, dense = index.faiss.search(np.ascontiguousarray(list(queries.values()), dtype=np.float32),
                                      # 用 len 将检索深度设为片段总数，使后续按项目过滤后仍有候选可选。
                                      len(index.chunks))
        # 用 tolist 转成 Python 排名列表，再由 zip 与 dict 为每条查询建立索引。
        self.dense = dict(zip(queries, dense.tolist()))
        # 调用 BM25.rank 为每条查询缓存词法排序，避免同一查询在变体间反复执行。
        self.sparse = {query: index.bm25.rank(query) for query in queries}

    # 按实验方案给单条查询取候选，必要时融合稠密与词法两路排名。
    def rank(self, query, variant, scope):
        # 按指定项目约束候选，截取前 40 项作为单路召回结果。
        def top(ranking):
            return [i for i in ranking if not scope or self.index.chunks[i].project == scope][:40]
        # 调用 top 从已缓存的稠密排序取候选，应用本轮的项目范围。
        dense = top(self.dense[query])
        if not variant.sparse:
            return dense
        # 词法权重非零时也对 BM25 排序调用 top，保证两路使用相同的过滤规则。
        lexical = top(self.sparse[query])
        # fuse 用指定权重按名次融合两路排序。稠密权重是 1，词法权重由方案控制。
        return fuse(dense, lexical, weights=(1, variant.sparse))

    # 按当前变体选择查询计划或规则拆分，合并各查询结果并返回候选片段 ID。
    def search(self, item, variant, k=5):
        question = item["question"]
        # 两次 dict.get 从缓存取当前题的 queries，缺少记录时用空查询计划触发回退。
        plan = self.plans.get(item["id"], {}).get("queries", ()) if variant.planned else ()
        if plan:
            queries = [(row["query"], row["project"]) for row in plan]
            if variant.original:
                # 用 append 把原始问题加入子查询，测量补一路原始检索会有什么影响。
                queries.append((question, None))
        else:
            # split_query 在规则拆分变体中把复合问题拆成若干子查询。
            parts = split_query(question) if variant.split else [question]
            # project_scope 从查询推断文档所属项目，只在启用范围过滤时调用。
            queries = [(q, project_scope(q) if variant.scope else None) for q in parts]
        # 每条查询调用 rank 得到各自的候选排序，保留分查询获取证据的机会。
        rankings = [self.rank(query, variant, scope) for query, scope in queries]
        # interleave 轮流从各排行选取并去重，最多取 k 个片段，最后转换为片段 ID。
        return [self.index.chunks[i].id for i in interleave(rankings, k)]


# 在一个题集上计算某一配置的整体和逐题检索指标。
def score(index, data, variant):
    rows = []
    for question in data:
        # 调用 groups 把本题标注定位到可接受的片段 ID 集合。
        expected = groups(question, index.index.chunks)
        # CompareIndex.search 执行选定变体，返回候选 ID 列表。
        top = index.search(question, variant)
        # 用 set.union 合并全部标注组，供候选精确率判断。
        eligible = set.union(*expected)
        # append 保存本题结果。len 记录需覆盖的证据组数，便于提取多证据题。
        rows.append({"id": question["id"], "required": len(expected), "ids": top,
                     # sum 统计前五个位置中属于标注证据的候选，以五为分母计算精确率。
                     "precision": sum(chunk in eligible for chunk in top) / 5,
                     # 调用 measure_hits 补上证据召回、命中、全覆盖和倒数排名。
                     **measure_hits(expected, top)})
    multi = [r for r in rows if r["required"] > 1]
    # len 统计题数，mean 按逐题指标计算宏平均，避免多证据题在均值中权重过高。
    return {"n": len(rows), "recall": mean(r["recall"] for r in rows),
            # mean 汇总逐题精确率和是否至少命中一组证据的标志。
            "precision": mean(r["precision"] for r in rows), "hit": mean(r["hit"] for r in rows),
            # sum 汇总完全覆盖题数，len 记录多证据题数。
            "full": sum(r["all"] for r in rows), "multi_n": len(multi),
            # 用 sum 汇总多证据题里的完全覆盖数，并附上逐题明细。
            "multi_full": sum(r["all"] for r in multi), "details": rows}


# 生成适合终端阅读的简版单组指标，完整报告仍保留逐题内容。
def summarize(row):
    # isinstance 检查浮点类型，只有浮点指标调用 round 保留四位小数。
    return {key: round(value, 4) if isinstance(value, float) else value
            # 用 items 遍历结果字段，跳过 details 以减小控制台输出。
            for key, value in row.items() if key != "details"}


# 收集每道题的原始问句和规则拆分问句，供各实验变体共用向量缓存。
def all_query_texts(data):
    # split_query 生成子查询，并展开到同一列表，统一参与后续编码。
    return [part for q in data for part in [q["question"], *split_query(q["question"])]]


# 命令行入口。加载题集和计划，运行检索消融并分别输出开发、回归和锁定验证结果。
def main():
    # 用 ArgumentParser 创建评测命令的选项解析器。
    parser = argparse.ArgumentParser(description="C12 retrieval ablations")
    # add_argument 注册 1200 字符分块的额外对照开关。
    parser.add_argument("--smaller-chunks", action="store_true")
    # add_argument 注册基于相邻段落相似度的分块对照开关。
    parser.add_argument("--semantic", action="store_true")
    # add_argument 注册读取缓存英文计划并增加相应变体的开关。
    parser.add_argument("--plans", action="store_true")
    # add_argument 注册对独立 challenge 题集的验证开关。
    parser.add_argument("--challenge", action="store_true")
    # add_argument 接收在开发阶段锁定的配置名，与基线一同跑独立验证。
    parser.add_argument("--choose", help="Challenge variant locked on development data")
    # parse_args 读取并校验传入命令的选项。
    args = parser.parse_args()
    # 创建实验共用的 Models 对象，确保各对照使用同样的编码模型。
    models = Models()
    # 调用 questions 加载原有题库，仅取有证据标注的题计算检索指标。
    data = [q for q in questions() if q["evidence"]]
    dev = [q for q in data if q["split"] == "dev"]
    holdout = [q for q in data if q["split"] == "holdout"]
    subset = {"dev": dev, "holdout": holdout}
    challenge = []
    if args.challenge:
        if not args.choose:
            # 用 parser.error 在未指定锁定方案时停止，防止在独立题集上遍历选型。
            parser.error("--challenge requires --choose")
        # 用 read_text 和 json.loads 加载新增验证集，再筛选有标注的题。
        challenge = [q for q in json.loads((ROOT / "evals/challenge.json").read_text(encoding="utf-8"))
                     if q["evidence"]]
    plans = {}
    if args.plans:
        for split in [*subset, *(["challenge"] if challenge else [])]:
            # 用 read_text 和 json.loads 取得该拆分的英文计划，再调用 update 按题号合入。
            plans.update(json.loads((CACHE / f"plans-{split}.json").read_text(encoding="utf-8")))
    # all_query_texts 列出原题与规则拆题，dict.fromkeys 保序去重，list 得到待编码列表。
    queries = list(dict.fromkeys(all_query_texts(dev + holdout + challenge) + [
        # values 遍历计划内容，get 只展开实际有查询列表的记录。
        row["query"] for value in plans.values() for row in value.get("queries", ())
    ]))
    # models.encode 批量编码待检索文本，再用 zip 和 dict 保存文本到向量的映射。
    embeddings = dict(zip(queries, models.encode(queries)))
    output = {}
    sizes = [("1900", 1900, None)]
    if args.smaller_chunks:
        # 调用 append 增加字符上限为 1200 的分块对照，保留原有 1900 字符基准。
        sizes.append(("1200", 1200, None))
    if args.semantic:
        # semantic_windows 生成可用的语义分块器，由 append 登记为另一组分块实验。
        sizes.append(("semantic", 1900, semantic_windows(models)))
    variants = (*VARIANTS, *MODEL_VARIANTS) if args.plans else VARIANTS
    for label, size, splitter in sizes:
        # 调用 load_corpus 按本组的尺寸和分块函数生成片段。
        chunks = load_corpus(size_limit=size, splitter=splitter)
        # 先用 Index 建索引，再创建 CompareIndex，为此分块预计算各查询的排名。
        index = CompareIndex(Index(models=models, chunks=chunks), embeddings, plans)
        for variant in variants:
            name = f"{label}-{variant.name}"
            try:
                # 用 items 遍历开发和回归题集，分别调用 score 得到当前变体的指标。
                output[name] = {key: score(index, data, variant) for key, data in subset.items()}
                if challenge and name in ("1900-vector", args.choose):
                    # 调用 score 只评纯向量基线和锁定配置在 challenge 题集的结果。
                    output[name]["challenge"] = score(index, challenge, variant)
            except ValueError as error:
                # str 提取失败详情，再由 print 立即输出配置名和错误，方便定位。
                print(name, str(error), flush=True)
                continue
            # items 遍历各评测集结果，summarize 压缩指标，print 把本组汇总输出到终端。
            print(name, {key: summarize(value) for key, value in output[name].items()}, flush=True)
    # 调用 save 保存完整结果，print 输出报告路径。独立验证与常规消融使用不同文件名。
    print(save("optimization-locked.json" if challenge else "optimization.json", output))


if __name__ == "__main__":
    # 直接执行模块时调用 main 开始检索策略比较。
    main()
