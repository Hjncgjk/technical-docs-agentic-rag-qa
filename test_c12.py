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
    def __init__(self):
        self.chunks = load_corpus()[:2]

    def search(self, query, k=5, mode="hybrid", project=None):
        return self.chunks[:k]

    def read(self, chunk_id):
        chunk = next(c for c in self.chunks if c.id == chunk_id)
        return {**chunk.summary(), "text": chunk.text}


class ScriptedModel:
    tokens = 131

    def __init__(self, messages):
        self.messages = iter(messages)

    async def next(self, sent, tools=None):
        return next(self.messages)


def tool_call(index, name, **arguments):
    return {"role": "assistant", "tool_calls": [{
        "id": f"call_{index}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}


def reply(**fields):
    return {"role": "assistant", "content": json.dumps(fields)}


class CorpusTests(unittest.TestCase):
    def test_curated_questions_resolve(self):
        chunks = load_corpus()
        for question in questions():
            with self.subTest(id=question["id"]):
                groups(question, chunks)

    def test_retrieval_ranking_and_evidence_group(self):
        bm25 = BM25(["body optional", "response_model parameter", "dependencies identifier"])
        self.assertEqual(bm25.rank("response_model")[0], 1)
        self.assertEqual(fuse([2, 0], [1, 0])[0], 0)
        self.assertEqual(fuse([2], [1], weights=(1.0, 0.25))[0], 2)
        self.assertEqual(measure_hits([{"a"}, {"b"}], ["a"])["recall"], 0.5)
        self.assertFalse(measure_hits([{"a"}, {"b"}], ["a"])["all"])

    def test_api_serves_ui_and_validates_question(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertIn("model_configured", client.get("/api/status").json())
            self.assertEqual(client.post("/api/ask", json={"question": "   "}).status_code, 422)

    def test_only_read_evidence_can_be_cited(self):
        phrase = json.dumps({"status": "answered", "answer": "结论", "citations": ["missing"]})
        with self.assertRaises(ValueError):
            checked_answer(phrase, {})


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_planned_retrieval_uses_search_scopes_and_deduplicates_reads(self):
        index = LocalIndex()
        first, second = (chunk.id for chunk in index.chunks)
        model = ScriptedModel([
            reply(queries=[{"query": "request body", "project": "fastapi"},
                           {"query": "model validation", "project": "pydantic"}]),
            reply(status="answered", answer="两个要点", citations=[first, second]),
        ])
        async with Client(create_server(index)) as client:
            output = await run("两个公共文档问题", "planned", model, MCPBridge(client),
                               retrieval_mode="weighted")
        self.assertEqual(output["status"], "answered")
        self.assertEqual([row["query"] for row in output["trace"] if row["tool"] == "search_docs"],
                         ["request body", "model validation"])
        self.assertEqual([row["ids"][0] for row in output["trace"] if row["tool"] == "read_chunk"],
                         [first, second])

    async def test_react_uses_mcp_search_read_and_review(self):
        index = LocalIndex()
        first, second = (c.id for c in index.chunks)
        model = ScriptedModel([
            tool_call(1, "search_docs", query="请求体模型"),
            tool_call(2, "read_chunk", chunk_id=first),
            reply(status="answered", answer="第一个要点", citations=[first]),
            reply(complete=False, query="另一个需要的片段", reason="第二个要点缺失"),
            tool_call(3, "read_chunk", chunk_id=second),
            reply(status="answered", answer="补齐两个要点", citations=[first, second]),
            reply(complete=True),
        ])
        async with Client(create_server(index)) as client:
            bridge = MCPBridge(client)
            self.assertEqual({x["function"]["name"] for x in await bridge.schemas()},
                             {"search_docs", "read_chunk"})
            output = await run("跨章节的两个要点", "guided", model, bridge)
        self.assertEqual(output["status"], "answered")
        self.assertEqual([c["id"] for c in output["citations"]], [first, second])
        self.assertTrue(any(t["origin"] == "coverage_check" for t in output["trace"]))
        self.assertEqual(output["total_tokens"], 131)

    async def test_direct_reply_does_not_call_mcp_tool(self):
        model = ScriptedModel([reply(status="direct", answer="你好！", citations=[])])
        async with Client(create_server(LocalIndex())) as client:
            result = await run("你好", "react", model, MCPBridge(client))
        self.assertEqual(result["trace"], [])


if __name__ == "__main__":
    unittest.main()
