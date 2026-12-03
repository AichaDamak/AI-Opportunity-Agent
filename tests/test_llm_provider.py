from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from groq import Groq, RateLimitError
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel

import src.llm_provider as llm_provider


class _SampleSchema(BaseModel):
    title: str
    skills: list[str]


def test_get_llm_provider_explicit_and_auto(monkeypatch):
    monkeypatch.setattr(llm_provider, "load_dotenv", lambda: None)

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert llm_provider.get_llm_provider() == "groq"

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert llm_provider.get_llm_provider() == "gemini"

    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    assert llm_provider.get_llm_provider() == "groq"

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm_provider.get_llm_provider() == "gemini"

    monkeypatch.setenv("LLM_PROVIDER", "invalid_provider")
    with pytest.raises(ValueError, match="LLM_PROVIDER invalide"):
        llm_provider.get_llm_provider()


def test_generate_text_and_structured_with_groq_mock():
    groq_client = MagicMock(spec=Groq)
    groq_client.chat = MagicMock()
    groq_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Réponse Groq"))]
    )
    assert llm_provider.generate_text("Bonjour", client=groq_client) == "Réponse Groq"

    groq_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='{"title": "Stage IA", "skills": ["Python"]}')
            )
        ]
    )
    parsed = llm_provider.generate_structured("Extrais", _SampleSchema, client=groq_client)
    assert parsed.title == "Stage IA"
    assert parsed.skills == ["Python"]


def test_groq_rate_limit_raises_runtime_error():
    groq_client = MagicMock(spec=Groq)
    groq_client.chat = MagicMock()
    fake_response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
    groq_client.chat.completions.create.side_effect = RateLimitError(
        "rate limit", response=fake_response, body=None
    )

    with pytest.raises(RuntimeError, match="Quota ou limite de débit Groq dépassée"):
        llm_provider.generate_text("Test", client=groq_client)


def test_get_chat_model_selects_groq_or_gemini(monkeypatch):
    monkeypatch.setattr(llm_provider, "load_dotenv", lambda: None)

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    groq_chat = llm_provider.get_chat_model()
    assert isinstance(groq_chat, ChatGroq)

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem_test_key")
    gemini_chat = llm_provider.get_chat_model()
    assert isinstance(gemini_chat, ChatGoogleGenerativeAI)
