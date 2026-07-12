import os
from langchain_mcp_adapters.client import MultiServerMCPClient


class MCPToolManager:
    """Manages the MCP filesystem server connection and exposes its tools."""

    def __init__(self, files_dir: str = None):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.files_dir = files_dir or os.path.join(project_root, "test_files")
        self._client = None

    def _build_client(self) -> MultiServerMCPClient:
        return MultiServerMCPClient(
            {
                "filesystem": {
                    "command": "npx",
                    "args": [
                        "-y",
                        "@modelcontextprotocol/server-filesystem",
                        self.files_dir,
                    ],
                    "transport": "stdio",
                }
            }
        )

    def get_client(self) -> MultiServerMCPClient:
        if self._client is None:
            self._client = self._build_client()
        return self._client

    async def get_tools(self):
        client = self.get_client()
        tools = await client.get_tools()
        return tools