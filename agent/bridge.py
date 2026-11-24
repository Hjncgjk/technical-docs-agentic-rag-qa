"""把 MCP 工具转成模型支持的 Tool Calling 定义。"""
from fastmcp import Client

TOOL_NAMES = {"search_docs", "read_chunk"}


class MCPBridge:
    def __init__(self, client: Client):
        self.client = client

    async def schemas(self) -> list[dict]:
        tools = await self.client.list_tools()
        found = {tool.name for tool in tools}
        if not TOOL_NAMES <= found:
            raise RuntimeError("检索服务缺少 search_docs 或 read_chunk。")
        return [{
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or tool.name,
                "parameters": tool.inputSchema,
            },
        } for tool in tools if tool.name in TOOL_NAMES]

    async def call(self, name: str, arguments: dict) -> dict:
        if name not in TOOL_NAMES:
            raise ValueError("未知工具。")
        response = await self.client.call_tool(name, arguments, timeout=35)
        data = response.structured_content
        if response.is_error or not isinstance(data, dict):
            raise RuntimeError("工具未返回有效数据。")
        # FastMCP 的结构化 dict 通常直接返回；兼容包装式输出。
        if set(data) == {"result"} and isinstance(data["result"], dict):
            return data["result"]
        return data
