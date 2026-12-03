import json
import os
from typing import Any, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from groq import APIConnectionError, APIStatusError, Groq, RateLimitError
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
SUPPORTED_PROVIDERS = {"groq", "gemini"}

SchemaT = TypeVar("SchemaT", bound=BaseModel)


def get_llm_provider(provider: str | None = None) -> str:
    """Détermine le fournisseur LLM actif ('groq' ou 'gemini') depuis .env."""
    load_dotenv()
    raw = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower()
    if raw:
        if raw not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"LLM_PROVIDER invalide : '{raw}'. Valeurs acceptées : {sorted(SUPPORTED_PROVIDERS)}"
            )
        return raw

    if os.getenv("GROQ_API_KEY", "").strip():
        return "groq"
    return "gemini"


def get_default_model(provider: str | None = None) -> str:
    """Retourne le nom du modèle par défaut pour le fournisseur actif."""
    load_dotenv()
    active = get_llm_provider(provider)
    if active == "groq":
        return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def _get_gemini_client() -> genai.Client:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Clé API Gemini introuvable (GEMINI_API_KEY).")
    return genai.Client(api_key=api_key)


def _get_groq_client() -> Groq:
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Clé API Groq introuvable (GROQ_API_KEY).")
    return Groq(api_key=api_key)


def _call_gemini(
    prompt: str,
    *,
    model_name: str | None = None,
    schema: type[SchemaT] | None = None,
    client: Any | None = None,
) -> str:
    active_client = client or _get_gemini_client()
    active_model = model_name or DEFAULT_GEMINI_MODEL

    kwargs: dict[str, Any] = {"model": active_model, "contents": prompt}
    if schema is not None:
        kwargs["config"] = genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
        )

    try:
        response = active_client.models.generate_content(**kwargs)
    except genai_errors.ClientError as exc:
        if exc.code == 429:
            raise RuntimeError(
                "Quota Gemini dépassé. Consulte ton tableau de bord "
                "et réessaie après la réinitialisation du quota."
            ) from exc
        raise
    except genai_errors.ServerError as exc:
        raise RuntimeError(
            "Le serveur Gemini rencontre un problème temporaire. Réessaie plus tard."
        ) from exc

    if not response.text:
        raise ValueError("Gemini n'a retourné aucun contenu.")
    return response.text.strip()


def _call_groq(
    prompt: str,
    *,
    model_name: str | None = None,
    schema: type[SchemaT] | None = None,
    client: Any | None = None,
) -> str:
    active_client = client or _get_groq_client()
    active_model = model_name or get_default_model("groq")

    messages: list[dict[str, str]] = []
    kwargs: dict[str, Any] = {"model": active_model}

    if schema is not None:
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        messages.append(
            {
                "role": "system",
                "content": (
                    "Tu es un extracteur de données strict. Réponds UNIQUEMENT avec un objet JSON "
                    f"valide respectant exactement ce schéma JSON :\n{schema_json}"
                ),
            }
        )
        kwargs["response_format"] = {"type": "json_object"}

    messages.append({"role": "user", "content": prompt})
    kwargs["messages"] = messages

    try:
        response = active_client.chat.completions.create(**kwargs)
    except RateLimitError as exc:
        raise RuntimeError(
            "Quota ou limite de débit Groq dépassée (429). Réessaie dans quelques instants."
        ) from exc
    except (APIStatusError, APIConnectionError) as exc:
        raise RuntimeError(
            f"Le serveur Groq rencontre un problème temporaire : {exc}"
        ) from exc

    content = response.choices[0].message.content if response.choices else None
    if not content:
        raise ValueError("Groq n'a retourné aucun contenu.")
    return content.strip()


def _is_groq_client(client: Any | None) -> bool:
    if isinstance(client, Groq):
        return True
    return client is not None and hasattr(client, "chat") and not hasattr(client, "models")


def generate_text(
    prompt: str,
    *,
    model_name: str | None = None,
    client: Any | None = None,
    provider: str | None = None,
) -> str:
    """Génère une réponse texte avec Groq ou Gemini."""
    if client is not None:
        if _is_groq_client(client):
            return _call_groq(prompt, model_name=model_name, client=client)
        return _call_gemini(prompt, model_name=model_name, client=client)

    active = get_llm_provider(provider)
    if active == "groq":
        return _call_groq(prompt, model_name=model_name or get_default_model("groq"))
    return _call_gemini(prompt, model_name=model_name or get_default_model("gemini"))


def generate_structured(
    prompt: str,
    schema: type[SchemaT],
    *,
    model_name: str | None = None,
    client: Any | None = None,
    provider: str | None = None,
) -> SchemaT:
    """Génère une réponse JSON structurée et validée par Pydantic."""
    if client is not None:
        raw = (
            _call_groq(prompt, model_name=model_name, schema=schema, client=client)
            if _is_groq_client(client)
            else _call_gemini(prompt, model_name=model_name, schema=schema, client=client)
        )
    else:
        active = get_llm_provider(provider)
        if active == "groq":
            raw = _call_groq(
                prompt,
                model_name=model_name or get_default_model("groq"),
                schema=schema,
            )
        else:
            raw = _call_gemini(
                prompt,
                model_name=model_name or get_default_model("gemini"),
                schema=schema,
            )
    return schema.model_validate_json(raw)


def get_chat_model(
    *,
    model_name: str | None = None,
    provider: str | None = None,
) -> ChatGroq | ChatGoogleGenerativeAI:
    """Retourne le modèle de chat LangChain (Groq ou Gemini) pour l'agent LangGraph."""
    load_dotenv()
    active = get_llm_provider(provider)
    if active == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Clé API Groq introuvable (GROQ_API_KEY).")
        return ChatGroq(
            model=model_name or get_default_model("groq"),
            api_key=api_key,
        )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Clé API Gemini introuvable (GEMINI_API_KEY).")
    return ChatGoogleGenerativeAI(
        model=model_name or get_default_model("gemini"),
        google_api_key=api_key,
    )
