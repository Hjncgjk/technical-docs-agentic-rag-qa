"""生成并保存盲检索计划。规划器只接收题目文本。"""
import argparse
import asyncio
import json

import settings
from agent.model import Model
from agent.planner import plan
from evals.evaluate import questions, save


async def collect(data, concurrency):
    slot = asyncio.Semaphore(concurrency)
    async def one(q):
        async with slot:
            model = Model()
            try:
                planned = await plan(model, q["question"])
                return q["id"], {"queries": [p.model_dump() for p in planned],
                                 "tokens": model.tokens, "model": model.name}
            except Exception as error:
                return q["id"], {"error": type(error).__name__}
            finally:
                await model.close()

    return dict(await asyncio.gather(*(one(q) for q in data)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout", "challenge"), required=True)
    args = parser.parse_args()
    if args.split == "challenge":
        data = json.loads((settings.ROOT / "evals/challenge.json").read_text(encoding="utf-8"))
    else:
        data = [q for q in questions() if q["split"] == args.split]
    results = asyncio.run(collect([q for q in data if q["evidence"]], 5))
    print(save(f"plans-{args.split}.json", results))
    print(json.dumps({"cases": len(results), "errors": sum("error" in r for r in results.values()),
                      "total_tokens": sum(r.get("tokens") or 0 for r in results.values())}))


if __name__ == "__main__":
    main()
