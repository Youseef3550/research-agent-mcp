import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


class LLMProvider:
    """Wraps the Gemini LLM setup so it's easy to swap models later."""

    def __init__(self, model_name: str = "models/gemini-3.5-flash", temperature: float = 0):
        self.model_name = model_name
        self.temperature = temperature
        self._llm = None

    def get_llm(self):
        if self._llm is None:
            self._llm = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                temperature=self.temperature,
            )
        return self._llm