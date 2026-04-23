"""
LLM factory — supports both local Ollama models and Groq API.

- CrewAI agents   → get_llm()           returns CrewAI LLM instance
- LangChain tools → get_langchain_llm() returns LangChain ChatOllama or ChatGroq
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

from utils.groq_rate_limit import (
    apply_litellm_completion_patch,
    build_chat_groq_with_rate_limit_retry,
)

# CrewAI uses LiteLLM for Groq — patch before any completion calls.
apply_litellm_completion_patch()

from crewai import LLM

# Models that use Ollama locally — add any new ollama models here
OLLAMA_MODELS = {
    "qwen3.5:latest",
    "gemma3:4b",
    "llama3.2:latest",
    "mistral:latest",
    "phi3:latest",
}

OLLAMA_BASE_URL = "http://localhost:11434"


def _is_ollama(model_name: str) -> bool:
    """Check if the model should use local Ollama."""
    return model_name in OLLAMA_MODELS or ":" in model_name


def _resolve_model(model_name: str | None) -> str:
    """Return clean model name, stripping groq/ prefix if present."""
    resolved = model_name or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    if resolved.startswith("groq/"):
        resolved = resolved[len("groq/"):]
    return resolved


def get_llm(model_name: str | None = None) -> LLM:
    """
    Return a CrewAI-native LLM for use in Agent(llm=...).
    Automatically routes to Ollama or Groq based on model name.
    """
    resolved = _resolve_model(model_name)

    if _is_ollama(resolved):
        # Ollama via LiteLLM — no API key needed
        return LLM(
            model=f"ollama/{resolved}",
            base_url=OLLAMA_BASE_URL,
            temperature=0.3,
        )
    else:
        # Groq via LiteLLM
        return LLM(
            model=f"groq/{resolved}",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.3,
            max_tokens=4096,
        )


def get_langchain_llm(model_name: str | None = None):
    """
    Return a LangChain LLM for use inside tool _run() methods.
    Automatically routes to ChatOllama or ChatGroq based on model name.
    """
    resolved = _resolve_model(model_name)

    if _is_ollama(resolved):
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=resolved,
            base_url=OLLAMA_BASE_URL,
            temperature=0.3,
        )
    else:
        return build_chat_groq_with_rate_limit_retry(
            api_key=os.getenv("GROQ_API_KEY"),
            model_name=resolved,
            temperature=0.3,
            max_tokens=4096,
        )