import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.llm_provider import generate_structured, get_llm_provider
from src.profile_analysis.document_extractor import extract_document
from .offer_schema import JobOffer

MAX_SINGLE_CALL_CHARS_GEMINI = 15000
MAX_SINGLE_CALL_CHARS_GROQ = 6000
CATALOG_CHUNK_CHARS_GEMINI = 12000
CATALOG_CHUNK_CHARS_GROQ = 5500


class JobOfferCatalog(BaseModel):
    """Liste d'offres ou de sujets extraits d'un catalogue."""

    offers: list[JobOffer] = Field(default_factory=list)


def _split_catalog_text(text: str, provider: str | None = None) -> list[str]:
    """Découpe un long catalogue en sections adaptées à la limite de tokens du LLM actif."""
    active = get_llm_provider(provider)
    max_single = MAX_SINGLE_CALL_CHARS_GROQ if active == "groq" else MAX_SINGLE_CALL_CHARS_GEMINI
    chunk_chars = CATALOG_CHUNK_CHARS_GROQ if active == "groq" else CATALOG_CHUNK_CHARS_GEMINI

    if len(text) <= max_single:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        if end < len(text):
            newline_pos = text.rfind("\n", start, end)
            if newline_pos > start + chunk_chars // 2:
                end = newline_pos
        chunks.append(text[start:end])
        start = end
    return chunks


def extract_job_offer(
    offer_path: str | Path,
    offer_id: str | None = None,
    client: Any | None = None,
) -> JobOffer:
    """Extrait une offre structurée (JobOffer) depuis un fichier PDF, image ou texte."""
    offer_text = extract_document(str(offer_path))
    if not offer_text.strip():
        raise ValueError("Le fichier d'offre ne contient aucun texte exploitable.")

    prompt = f"""
    Tu es un assistant spécialisé dans l'analyse d'offres d'emploi et de stage.

    Analyse l'offre suivante et extrais ses informations structurées.

    Instructions :
    - Extrais uniquement les informations présentes dans le texte.
    - N'invente aucune information.
    - Si une information (entreprise, lieu, type de contrat) est absente, laisse le champ vide.
    - Liste séparément les compétences obligatoires (required_skills) et souhaitées (preferred_skills).
    - Rédige un résumé fidèle dans description.

    Offre :
    {offer_text}
    """

    offer = generate_structured(prompt, JobOffer, client=client)
    if offer_id:
        offer.id = offer_id
    elif not offer.id or not offer.id.strip():
        offer.id = f"offer-{uuid.uuid4().hex[:8]}"

    return offer


def extract_job_catalog(
    catalog_path: str | Path,
    client: Any | None = None,
) -> list[JobOffer]:
    """Extrait tous les sujets / offres contenus dans un catalogue (PDF, image ou texte)."""
    catalog_text = extract_document(str(catalog_path))
    if not catalog_text.strip():
        raise ValueError("Le catalogue ne contient aucun texte exploitable.")

    extracted: list[JobOffer] = []
    seen_keys: set[tuple[str, str]] = set()

    for chunk in _split_catalog_text(catalog_text):
        prompt = f"""
        Tu es un assistant spécialisé dans l'analyse de catalogues de stages et de sujets PFE.

        Extrais TOUS les sujets / offres distincts présents dans cet extrait de catalogue.

        Instructions :
        - Crée une entrée par sujet / offre distinct.
        - Extrais uniquement les informations présentes dans le texte, sans rien inventer.
        - Si une information (entreprise, lieu, type de contrat) est absente, laisse le champ vide.
        - Liste les compétences obligatoires dans required_skills et souhaitées dans preferred_skills.
        - Rédige un résumé fidèle de chaque sujet dans description.

        Catalogue :
        {chunk}
        """
        parsed = generate_structured(prompt, JobOfferCatalog, client=client)
        for offer in parsed.offers:
            title_key = offer.title.strip().lower()
            company_key = offer.company.strip().lower()
            if not title_key or (title_key, company_key) in seen_keys:
                continue
            seen_keys.add((title_key, company_key))
            if not offer.id or not offer.id.strip():
                offer.id = f"offer-{uuid.uuid4().hex[:8]}"
            extracted.append(offer)

    if not extracted:
        raise ValueError("Aucun sujet ou offre exploitable n'a été détecté dans le catalogue.")

    return extracted
