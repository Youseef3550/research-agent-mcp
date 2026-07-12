import asyncio
from langchain_core.messages import HumanMessage
from core.agent import ResearchAgent


class ResearchApp:
    """Entry-point runner: builds the agent, prints its architecture, runs a query."""

    def __init__(self):
        self.agent = ResearchAgent()
        self.app = None

    async def setup(self):
        self.app = await self.agent.build()

    def print_graph_architecture(self):
        print("\n" + "=" * 50)
        print("GRAPH ARCHITECTURE")
        print("=" * 50)
        try:
            print(self.app.get_graph().draw_ascii())
        except Exception:
            print(self.app.get_graph().draw_mermaid())
        print("=" * 50 + "\n")

    async def run_query(self, question: str):
        result = await self.app.ainvoke({"messages": [HumanMessage(content=question)]})
        print("\nFINAL ANSWER:\n")
        print(result["messages"][-1].content)

    async def run(self):
        await self.setup()
        self.print_graph_architecture()
        question = "Summarize the contents of the files in the test_files folder."
        await self.run_query(question)


if __name__ == "__main__":
    asyncio.run(ResearchApp().run())