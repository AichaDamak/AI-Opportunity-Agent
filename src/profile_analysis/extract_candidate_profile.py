import os
from typing import Any

from dotenv import load_dotenv
from google import genai

from src.llm_provider import generate_structured, get_llm_provider
from .candidate_schema import CandidateProfile
from .document_extractor import extract_document

load_dotenv()
_api_key = os.getenv("GEMINI_API_KEY", "").strip()
client = genai.Client(api_key=_api_key) if _api_key else None


def extract_candidate_profile(cv_path: str, client: Any | None = None) -> CandidateProfile:
    """Extrait les informations structurées d'un CV via le fournisseur LLM actif (Groq ou Gemini)."""
    cv_text = extract_document(cv_path)

    if not cv_text.strip():
        raise ValueError("Le CV ne contient aucun texte exploitable.")

    prompt = f"""
    Tu es un assistant spécialisé dans l'analyse de CV.

    Analyse le CV suivant et extrais les informations du candidat.

    Instructions :
    - Extrais uniquement les informations présentes dans le CV.
    - N'invente aucune information.
    - Si une information est absente, laisse le champ vide.
    - Classe les compétences dans les catégories appropriées.
    - Résume les expériences et les projets de manière fidèle.

    CV :
    {cv_text}
    """

    active_client = client
    if active_client is None and get_llm_provider() == "gemini":
        active_client = globals().get("client")

    return generate_structured(prompt, CandidateProfile, client=active_client)
