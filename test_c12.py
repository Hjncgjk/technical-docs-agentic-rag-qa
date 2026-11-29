"""无需模型下载或付费接口的合同测试。"""
import json
import unittest

from fastmcp import Client
from fastapi.testclient import TestClient

from agent.bridge import MCPBridge
from agent.loop import checked_answer, run
from api import app
from evals.evaluate import groups, measure_hits, questions
from mcp_server import create_server
from rag.corpus import load_corpus
from rag.retrieval import BM25, fuse


class LocalIndex:
    # 用两段真实语料模拟索引，让 MCP 测试可以跑通而不需要启动嵌入模型。
    def __init__(self):
        # load_corpus 复用真实的片段结构与 ID，测试只保留开头两段以固定候选和顺序。
        self.chunks = load_corpus()[:2]

    # 实现 MCP 搜索工具所需的 Index.search 接口，返回固定候选以隔离检索算法的影响。
    def search(self, query, k=5, mode="hybrid", project=None):
        return self.chunks[:k]

    # 实现 Index.read 的测试替身，供 Agent 按片段 ID 读取原文。
    def read(self, chunk_id):
        # next 从测试候选中找出第一个 ID 相符的片段。
        chunk = next(c for c in self.chunks if c.id == chunk_id)
        # summary 生成和真实检索相同的元数据，再加上 read 工具返回的全文。
        return {**chunk.summary(), "text": chunk.text}


class ScriptedModel:
    tokens = 131

    # 保存预先写好的模型消息，使 Agent 的工具调用顺序可以在本地稳定复现。
    def __init__(self, messages):
        # iter 生成迭代器，后续每调用一次模型就消费一条固定消息。
        self.messages = iter(messages)

    # 模拟真实 Model.next 的异步接口，按脚本返回工具请求或答案。
    async def next(self, sent, tools=None):
        # next 取下一条消息，脚本用尽时会报错，帮助发现 Agent 多调用了模型。
        return next(self.messages)


# 构造模型发起调用的消息，供测试检查工具选择、参数和工具结果回传。
def tool_call(index, name, **arguments):
    return {"role": "assistant", "tool_calls": [{
        "id": f"call_{index}", "type": "function",
        # json.dumps 将参数转换为模型协议使用的 JSON 字符串，Agent 随后按真实流程解析。
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}


# 构造模型以 assistant 内容返回的消息，例如规划、证据检查或最终回答。
def reply(**fields):
    # json.dumps 把各类字段写进 content，触发 Agent 自己的结构化结果解析。
    return {"role": "assistant", "content": json.dumps(fields)}


class CorpusTests(unittest.TestCase):
    # 验证固定题库中的证据标注可以在当前语料切片中找到。
    def test_curated_questions_resolve(self):
        # load_corpus 按线上使用的方式加载语料，避免用人工简化的片段掩盖标注问题。
        chunks = load_corpus()
        # questions 读取项目自建的固定题库。
        for question in questions():
            # subTest 在断言失败时标出具体题号，方便在题库里定位。
            with self.subTest(id=question["id"]):
                # groups 把标注映射为真实片段 ID，无法匹配时会直接报错。
                groups(question, chunks)

    # 用小规模示例核对关键词排序、等权和加权 RRF，以及多证据命中规则。
    def test_retrieval_ranking_and_evidence_group(self):
        # BM25 为三段简短示例建立词法索引。
        bm25 = BM25(["body optional", "response_model parameter", "dependencies identifier"])
        # rank 为术语匹配排序，assertEqual 确认唯一含该术语的片段排第一。
        self.assertEqual(bm25.rank("response_model")[0], 1)
        # fuse 在等权时优先考虑两路都有的片段，assertEqual 固定这一排名行为。
        self.assertEqual(fuse([2, 0], [1, 0])[0], 0)
        # fuse 带入指定权重后，应让同为各路首位的向量候选领先。
        self.assertEqual(fuse([2], [1], weights=(1.0, 0.25))[0], 2)
        # measure_hits 计算必要证据的覆盖比例，assertEqual 验证这次只命中一半。
        self.assertEqual(measure_hits([{"a"}, {"b"}], ["a"])["recall"], 0.5)
        # assertFalse 检查同一场景的全覆盖标志，避免将部分命中算作找齐。
        self.assertFalse(measure_hits([{"a"}, {"b"}], ["a"])["all"])

    # 验证 FastAPI 能返回网页，同时能在问答前拦截空白输入。
    def test_api_serves_ui_and_validates_question(self):
        # TestClient 在测试进程内执行 HTTP 请求，省去另外启动 Uvicorn 进程。
        with TestClient(app) as client:
            # get 访问根路径，assertEqual 检查静态网页返回成功。
            self.assertEqual(client.get("/").status_code, 200)
            # get 读取状态接口，json 解析响应，assertIn 检查网页需要的配置状态字段。
            self.assertIn("model_configured", client.get("/api/status").json())
            # post 模拟提交空白问题，assertEqual 验证 Pydantic 返回 422。
            self.assertEqual(client.post("/api/ask", json={"question": "   "}).status_code, 422)

    # 验证引用 ID 必须来自本轮已读取的原文。
    def test_only_read_evidence_can_be_cited(self):
        # json.dumps 模拟模型输出，其中 missing 从未被本轮工具读取。
        phrase = json.dumps({"status": "answered", "answer": "结论", "citations": ["missing"]})
        # assertRaises 把 ValueError 设为此次校验的预期结果。
        with self.assertRaises(ValueError):
            # checked_answer 接收空的已读证据列表，因此会拒绝模型提供的引用 ID。
            checked_answer(phrase, {})


class AgentTests(unittest.IsolatedAsyncioTestCase):
    # 验证英文规划分别搜索两个文档库，重复召回的片段只读一次。
    async def test_planned_retrieval_uses_search_scopes_and_deduplicates_reads(self):
        # LocalIndex 给两次搜索提供相同候选，便于在轨迹中直接检查去重效果。
        index = LocalIndex()
        first, second = (chunk.id for chunk in index.chunks)
        # ScriptedModel 按顺序返回规划和答案，使测试不受真实模型输出波动影响。
        model = ScriptedModel([
            # 第一条 reply 把两个库的查询交给 planned 分支执行。
            reply(queries=[{"query": "request body", "project": "fastapi"},
                           {"query": "model validation", "project": "pydantic"}]),
            # 第二条 reply 用两个已读片段构造完整回答，供引用校验使用。
            reply(status="answered", answer="两个要点", citations=[first, second]),
        ])
        # create_server 注册真实工具，Client 直接连接内存中的服务，省去监听 TCP 端口。
        async with Client(create_server(index)) as client:
            # MCPBridge 接到真实的 Agent.run，传入 planned 和 weighted 来测规划检索分支。
            output = await run("两个公共文档问题", "planned", model, MCPBridge(client),
                               retrieval_mode="weighted")
        # assertEqual 验证此轮问答的最终状态是已回答。
        self.assertEqual(output["status"], "answered")
        # 再用 assertEqual 核对搜索轨迹，确认两个计划子查询都确实被执行。
        self.assertEqual([row["query"] for row in output["trace"] if row["tool"] == "search_docs"],
                         ["request body", "model validation"])
        # 用读取轨迹比对片段 ID，确认两个候选都读到了，而且各读一次。
        self.assertEqual([row["ids"][0] for row in output["trace"] if row["tool"] == "read_chunk"],
                         [first, second])

    # 验证 ReAct 能搜索、读原文，并在覆盖检查发现缺证据时触发一轮补查。
    async def test_react_uses_mcp_search_read_and_review(self):
        # LocalIndex 提供两个可引用片段，便于检查补查前后的引用是否齐全。
        index = LocalIndex()
        first, second = (c.id for c in index.chunks)
        # ScriptedModel 按一条含补查的固定轨迹返回消息，使覆盖检查可以稳定复现。
        model = ScriptedModel([
            # tool_call 先让模型请求查找与初始问题有关的候选。
            tool_call(1, "search_docs", query="请求体模型"),
            # tool_call 接着只读取第一个候选，为初版答案缺证据的场景做准备。
            tool_call(2, "read_chunk", chunk_id=first),
            # reply 生成只覆盖第一个要点的初版答案。
            reply(status="answered", answer="第一个要点", citations=[first]),
            # reply 模拟覆盖检查发现第二个要点缺失，并提供补查关键词。
            reply(complete=False, query="另一个需要的片段", reason="第二个要点缺失"),
            # tool_call 在补查后请求第二个片段的全文。
            tool_call(3, "read_chunk", chunk_id=second),
            # reply 用两条原文证据生成覆盖所有要点的新答案。
            reply(status="answered", answer="补齐两个要点", citations=[first, second]),
            # reply 表示新答案通过覆盖检查，允许流程结束。
            reply(complete=True),
        ])
        # create_server 和 Client 运行进程内 MCP，让测试覆盖真实的工具注册。
        async with Client(create_server(index)) as client:
            # MCPBridge 适配刚建立的连接，供测试发现工具和执行问答。
            bridge = MCPBridge(client)
            # schemas 读取工具清单，assertEqual 确认模型会拿到搜索与全文读取两个工具。
            self.assertEqual({x["function"]["name"] for x in await bridge.schemas()},
                             {"search_docs", "read_chunk"})
            # run 使用 guided 执行整轮问答，触发比普通 ReAct 多出的覆盖检查。
            output = await run("跨章节的两个要点", "guided", model, bridge)
        # assertEqual 确认补查后答案成功生成。
        self.assertEqual(output["status"], "answered")
        # 再核对最终引用的 ID，确保补查确实影响答案的证据列表。
        self.assertEqual([c["id"] for c in output["citations"]], [first, second])
        # any 检查轨迹中至少存在一次覆盖检查触发的动作，assertTrue 固定这个要求。
        self.assertTrue(any(t["origin"] == "coverage_check" for t in output["trace"]))
        # assertEqual 验证输出报告沿用模型客户端汇总的 token 数值。
        self.assertEqual(output["total_tokens"], 131)

    # 验证普通问候可以直接回答，工具执行轨迹为空。
    async def test_direct_reply_does_not_call_mcp_tool(self):
        # reply 构造无引用的 direct 消息，ScriptedModel 在本次问候中只返回这一条。
        model = ScriptedModel([reply(status="direct", answer="你好！", citations=[])])
        # 通过 LocalIndex、create_server 和 Client 准备好一套可用工具供测试场景调用。
        async with Client(create_server(LocalIndex())) as client:
            # run 用 react 处理问候，MCPBridge 可供调用，实际工具动作由模型消息决定。
            result = await run("你好", "react", model, MCPBridge(client))
        # assertEqual 检查动作列表为空，区分工具发现和真正执行工具。
        self.assertEqual(result["trace"], [])


if __name__ == "__main__":
    # unittest.main 在直接执行本文件时发现并运行上述单元测试。
    unittest.main()
