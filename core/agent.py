from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from core.llm import LLMProvider
from core.mcp_tools import MCPToolManager


class ResearchState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


class ResearchAgent:
    """Builds and owns the LangGraph research agent (agent <-> tools loop)."""

    SYSTEM_PROMPT = """You are a research assistant with access to filesystem tools via MCP.
Use the available tools to read files and answer the user's research question.
Be concise and mention which file each piece of information came from."""

    def __init__(self, llm_provider: LLMProvider = None, tool_manager: MCPToolManager = None):
        self.llm_provider = llm_provider or LLMProvider()
        self.tool_manager = tool_manager or MCPToolManager()
        self.tools = None
        self.llm_with_tools = None
        self.graph = None

    async def _setup(self):
        self.tools = await self.tool_manager.get_tools()
        llm = self.llm_provider.get_llm()
        self.llm_with_tools = llm.bind_tools(self.tools)

    def _call_model(self, state: ResearchState):
        messages = list(state["messages"])
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=self.SYSTEM_PROMPT)] + messages
        response = self.llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def _should_continue(self, state: ResearchState):
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return END

    def _build_graph(self):
        tool_node = ToolNode(self.tools)

        graph = StateGraph(ResearchState)
        graph.add_node("agent", self._call_model)
        graph.add_node("tools", tool_node)
        graph.set_entry_point("agent")
        graph.add_conditional_edges(
            "agent", self._should_continue, {"tools": "tools", END: END}
        )
        graph.add_edge("tools", "agent")

        return graph.compile()

    async def build(self):
        await self._setup()
        self.graph = self._build_graph()
        return self.graph