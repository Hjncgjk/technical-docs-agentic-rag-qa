"""把 MCP 工具转成模型支持的 Tool Calling 定义。"""
from fastmcp import Client

TOOL_NAMES = {"search_docs", "read_chunk"}


class MCPBridge:
    # 接收已经连接的 FastMCP 客户端，供工具发现和执行共用。
    def __init__(self, client: Client):
        self.client = client

    # 读取检索服务注册的工具，把参数说明转换成模型能接收的 Tool Calling 定义。
    async def schemas(self) -> list[dict]:
        # list_tools() 向 MCP 服务获取工具名、用途和输入结构，工具说明统一由服务端维护。
        tools = await self.client.list_tools()
        found = {tool.name for tool in tools}
        if not TOOL_NAMES <= found:
            # 构造 RuntimeError，发现任一必需工具缺失时提前结束问答。
            raise RuntimeError("检索服务缺少 search_docs 或 read_chunk。")
        # 保留本项目允许使用的两个工具，并把 MCP 的 inputSchema 放进模型定义的 parameters 字段。
        return [{
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or tool.name,
                "parameters": tool.inputSchema,
            },
        } for tool in tools if tool.name in TOOL_NAMES]

    # 将已选定的工具名和参数发给检索服务，并统一提取返回的结果字典。
    async def call(self, name: str, arguments: dict) -> dict:
        if name not in TOOL_NAMES:
            # 通过 ValueError 拒绝白名单之外的工具名，避免转发给 MCP 服务。
            raise ValueError("未知工具。")
        # call_tool() 通过已连接的 FastMCP 客户端执行工具，最多等待 35 秒。
        response = await self.client.call_tool(name, arguments, timeout=35)
        data = response.structured_content
        # isinstance() 检查返回是否为字典，后面的 Agent 要按字段读取命中或原文。
        if response.is_error or not isinstance(data, dict):
            # 构造 RuntimeError，将工具报错和返回格式异常交给上层统一处理。
            raise RuntimeError("工具未返回有效数据。")
        # set() 检查是否只有 result 键，再用 isinstance() 确认内部是字典，以兼容包装式输出。
        if set(data) == {"result"} and isinstance(data["result"], dict):
            return data["result"]
        return data
