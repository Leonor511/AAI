
import os

from crewai import LLM
from dotenv import load_dotenv

load_dotenv()


def get_crew_llm(temperature: float = 0.2) -> LLM:
    model = os.getenv("LLM_MODEL", "gemma4:e4b")
    return LLM(
        model=model if model.startswith("openai/") else f"openai/{model}",
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.getenv("LLM_API_KEY", "ollama"),
        temperature=temperature,
    )
