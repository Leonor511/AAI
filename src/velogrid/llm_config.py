"""LLM settings read from .env.

Gemini models use CrewAI's native Gemini connection: through the
OpenAI-compatible endpoint, tool calls fail ("missing thought_signature").
Other models (Ollama, OpenAI...) work as in the class guide.
"""
import os

from crewai import LLM
from dotenv import load_dotenv

load_dotenv()


def get_crew_llm(temperature: float = 0.2) -> LLM:
    model = os.getenv("LLM_MODEL", "gemma4:e4b")
    api_key = os.getenv("LLM_API_KEY", "ollama")

    if model.startswith("gemini"):
        name = model if model.startswith("gemini/") else f"gemini/{model}"
        return LLM(model=name, api_key=api_key, temperature=temperature)

    return LLM(
        model=model if model.startswith("openai/") else f"openai/{model}",
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        api_key=api_key,
        temperature=temperature,
    )
