"""可配置的 OpenAI 兼容接口。单次聊天可以触发多次模型调用。"""
import os
from urllib.parse import urlsplit

from openai import AsyncOpenAI


# 从环境变量整理模型接口地址和密钥，按实际目标决定是否沿用 DeepSeek 密钥。
def connection() -> tuple[str, str | None]:
    # getenv() 取自定义地址，strip() 去除首尾空白，rstrip() 统一移除地址末尾的斜杠。
    base = (os.getenv("C12_LLM_BASE_URL") or "https://api.deepseek.com").strip().rstrip("/")
    # getenv() 读取 C12 专用密钥，使兼容接口可以使用自己的凭据。
    key = os.getenv("C12_LLM_API_KEY")
    # urlsplit() 解析协议和主机名，下面按这两项确认目标确实是 DeepSeek 官方 HTTPS 地址。
    target = urlsplit(base)
    if not key and target.scheme == "https" and target.hostname == "api.deepseek.com":
        # getenv() 回退读取已有的 DeepSeek 密钥，仅对上面的官方地址生效。
        key = os.getenv("DEEPSEEK_API_KEY")
    return base, key


# 给网页状态接口和命令行提供密钥是否已配置的检查。
def configured() -> bool:
    # connection() 返回地址和密钥，bool() 只报告第二项是否非空。
    return bool(connection()[1])


class Model:
    # 为一次问答建立可复用的异步模型客户端，并准备逐次调用的 Token 记账。
    def __init__(self):
        # connection() 从同一套配置中确定模型地址和对应密钥。
        base, key = connection()
        if not key:
            # 构造 ValueError，在发送请求前提示缺少模型密钥。
            raise ValueError("请设置 DEEPSEEK_API_KEY 或 C12_LLM_API_KEY。")
        # getenv() 支持按配置替换模型名称，默认使用 deepseek-flash。
        self.name = os.getenv("C12_LLM_MODEL") or "deepseek-flash"
        self.options = {"extra_body": {"thinking": {"type": "disabled"}}} if base in {
            "https://api.deepseek.com", "https://api.deepseek.com/v1"
        } else {}
        # 创建 AsyncOpenAI 客户端，通过同一接口适配 DeepSeek 和其他 OpenAI 兼容服务。
        self.client = AsyncOpenAI(api_key=key, base_url=base, timeout=50, max_retries=1)
        self.usages = []

    # 发送当前对话和可选工具定义，返回 Agent 下一步可用的消息字典。
    async def next(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        # chat.completions.create() 调用模型，模型可以返回普通文本或待执行的工具请求。
        response = await self.client.chat.completions.create(
            model=self.name, messages=messages, temperature=0, max_tokens=1250,
            **({"tools": tools} if tools else {}), **self.options,
        )
        # append() 记录当次请求的总 Token 数，缺失用量时留空以便正确处理汇总。
        self.usages.append(response.usage.total_tokens if response.usage else None)
        message = response.choices[0].message
        # model_dump() 把 SDK 消息转成字典，只保留对话循环使用的非空字段。
        data = message.model_dump(exclude_none=True, include={"content", "tool_calls", "role"})
        # get() 安全获取可选工具请求，模型直接生成答案时用空序列跳过循环。
        for call in data.get("tool_calls", ()):
            # 只保留工具名和参数，方便把消息交给接受字段较少的兼容接口。
            call["function"] = {k: call["function"][k] for k in ("name", "arguments")}
        return data

    # 汇总本轮模型调用的 Token 数，部分用量缺失时保留未知状态。
    @property
    def tokens(self) -> int | None:
        # any() 检查是否存在缺失的单次用量，避免将不完整总和当成完整计费数据。
        if not self.usages or any(count is None for count in self.usages):
            return None
        # sum() 将每次调用报告的 Token 数相加，供问答结果和评测读取。
        return sum(self.usages)

    # 在一轮问答或评测结束后释放模型客户端持有的连接。
    async def close(self):
        # close() 关闭 AsyncOpenAI 客户端，归还底层 HTTP 连接资源。
        await self.client.close()
