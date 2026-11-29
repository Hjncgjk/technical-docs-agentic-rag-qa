"""生成并保存盲检索计划。规划器只接收题目文本。"""
import argparse
import asyncio
import json

import settings
from agent.model import Model
from agent.planner import plan
from evals.evaluate import questions, save


# 为每道有证据标注的题目运行一次规划，并汇总英文子查询和模型用量。
async def collect(data, concurrency):
    # Semaphore 把同时进行的模型请求限制在 concurrency 路，避免一次发出整批请求。
    slot = asyncio.Semaphore(concurrency)
    # 独立处理一道题。传给规划器的只有题干，标准答案和标注证据不参与规划。
    async def one(q):
        async with slot:
            # 为当前题创建 Model 客户端，使 token 用量只归到这次规划。
            model = Model()
            try:
                # 调用 agent.planner.plan 将题干转为带检索范围的英文子查询。
                planned = await plan(model, q["question"])
                # 逐个调用 Pydantic 的 model_dump 将查询对象转成字典，再与模型和用量一同记录。
                return q["id"], {"queries": [p.model_dump() for p in planned],
                                 "tokens": model.tokens, "model": model.name}
            except Exception as error:
                # 用 type(error).__name__ 记录失败类型，保留题目编号以便重跑。
                return q["id"], {"error": type(error).__name__}
            finally:
                # 调用 Model.close 关闭这道题的异步客户端，成功和失败都释放连接。
                await model.close()

    # 用 gather 等待各题的 one 协程，再把它们返回的「题号、结果」二元组交给 dict 按题号索引。
    return dict(await asyncio.gather(*(one(q) for q in data)))


# 命令行入口。选择题集、生成检索计划、保存逐题结果并打印汇总。
def main():
    # 用 ArgumentParser 创建参数解析器，将模块描述作为帮助文字。
    parser = argparse.ArgumentParser(description=__doc__)
    # add_argument 把 --split 限定为开发、留出或新增验证题集，启动时必须指定。
    parser.add_argument("--split", choices=("dev", "holdout", "challenge"), required=True)
    # parse_args 读取并校验命令行参数。
    args = parser.parse_args()
    if args.split == "challenge":
        # read_text 读取独立验证集文件，json.loads 将 JSON 数组解析成题目字典列表。
        data = json.loads((settings.ROOT / "evals/challenge.json").read_text(encoding="utf-8"))
    else:
        # questions 加载并校验原题库，列表推导式取出选中的开发集或留出集。
        data = [q for q in questions() if q["split"] == args.split]
    # asyncio.run 启动事件循环，用 collect 为有证据标注的题生成计划，上限为五道题并发。
    results = asyncio.run(collect([q for q in data if q["evidence"]], 5))
    # save 将计划写到缓存目录，print 输出保存路径供检索对照脚本使用。
    print(save(f"plans-{args.split}.json", results))
    # len 和 sum 统计题数、异常数及 token 总数，values 遍历结果，get 为缺少用量的题提供零值。
    print(json.dumps({"cases": len(results), "errors": sum("error" in r for r in results.values()),
                      # json.dumps 将汇总转为 JSON，外层 print 将其输出到终端。
                      "total_tokens": sum(r.get("tokens") or 0 for r in results.values())}))


if __name__ == "__main__":
    # 直接运行模块时进入 main 执行规划任务。
    main()
