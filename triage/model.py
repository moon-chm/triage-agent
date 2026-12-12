"""Pick the chat model from TRIAGE_MODEL, written as provider:name."""

import os

DEFAULT = "groq:openai/gpt-oss-120b"


def model_name() -> str:
    return os.getenv("TRIAGE_MODEL", DEFAULT)


def get_model():
    provider, _, name = model_name().partition(":")
    if provider == "groq":
        if not os.getenv("GROQ_API_KEY"):
            raise SystemExit("GROQ_API_KEY is not set. Add it to .env, or set TRIAGE_MODEL=ollama:<model>.")
        from langchain_groq import ChatGroq

        return ChatGroq(model=name, temperature=0, max_retries=5)
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=name, temperature=0)
    raise SystemExit(f"Unknown provider '{provider}'. Use groq: or ollama:.")
