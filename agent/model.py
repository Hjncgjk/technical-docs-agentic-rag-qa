"""可配置的 OpenAI 兼容接口。单次聊天可以触发多次模型调用。"""
import os
from urllib.parse import urlsplit

from openai import AsyncOpenAI


def connection() -> tuple[str, str | None]:
    base = (os.getenv("C12_LLM_BASE_URL") or "https://api.deepseek.com").strip().rstrip("/")
    key = os.getenv("C12_LLM_API_KEY")
    target = urlsplit(base)
    if not key and target.scheme == "https" and target.hostname == "api.deepseek.com":
        key = os.getenv("DEEPSEEK_API_KEY")
    return base, key


def configured() -> bool:
    return bool(connection()[1])


class Model:
    def __init__(self):
        base, key = connection()
        if not key:
            raise ValueError("请设置 DEEPSEEK_API_KEY 或 C12_LLM_API_KEY。")
        self.name = os.getenv("C12_LLM_MODEL") or "deepseek-flash"
        self.options = {"extra_body": {"thinking": {"type": "disabled"}}} if base in {
            "https://api.deepseek.com", "https://api.deepseek.com/v1"
        } else {}
        self.client = AsyncOpenAI(api_key=key, base_url=base, timeout=50, max_retries=1)
        self.usages = []

    async def next(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        response = await self.client.chat.completions.create(
            model=self.name, messages=messages, temperature=0, max_tokens=1250,
            **({"tools": tools} if tools else {}), **self.options,
        )
        self.usages.append(response.usage.total_tokens if response.usage else None)
        message = response.choices[0].message
        data = message.model_dump(exclude_none=True, include={"content", "tool_calls", "role"})
        for call in data.get("tool_calls", ()):
            # 部分兼容接口不会接受 SDK 返回的额外字段。
            call["function"] = {k: call["function"][k] for k in ("name", "arguments")}
        return data

    @property
    def tokens(self) -> int | None:
        if not self.usages or any(count is None for count in self.usages):
            return None
        return sum(self.usages)

    async def close(self):
        await self.client.close()
