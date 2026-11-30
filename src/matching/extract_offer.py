import os
import uuid
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from src.profile_analysis.document_extractor import extract_document
from .offer_schema import JobOffer

MODEL_NAME = "gemini-3.5-flash"
MAX_SINGLE_CALL_CHARS = 15000
CATALOG_CHUNK_CHARS = 12000
SchemaT = TypeVar("SchemaT", bound=BaseModel)


class JobOfferCatalog(BaseModel):
    """Liste d'offres ou de sujets extraits d'un catalogue."""

    offers: list[JobOffer] = Field(default_factory=list)


def _get_gemini_client() -> genai.Client:
    """Initialise le client Gemini à la demande à partir de .env."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Clé API Gemini introuvable.")
    return genai.Client(api_key=api_key)


def _generate_structured(
    prompt: str,
    schema: type[SchemaT],
    client: genai.Client | None = None,
) -> SchemaT:
    """Appelle Gemini avec validation Pydantic et gestion centralisée des erreurs."""
    active_client = client or _get_gemini_client()
    try:
        response = active_client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
            ),
        )
    except errors.ClientError as exc:
        if exc.code == 429:
            raise RuntimeError(
                "Quota Gemini dépassé. Consulte ton tableau de bord "
                "et réessaie après la réinitialisation du quota."
            ) from exc
        raise
    except errors.ServerError as exc:
        raise RuntimeError(
            "Le serveur Gemini rencontre un problème temporaire. "
            "Réessaie plus tard."
        ) from exc

    if not response.text:
        raise ValueError("Gemini n'a retourné aucun contenu.")

    return schema.model_validate_json(response.text)


def _split_catalog_text(text: str, max_chars: int = CATALOG_CHUNK_CHARS) -> list[str]:
    """Découpe un long catalogue en sections lisibles pour ne pas saturer le LLM."""
    if len(text) <= MAX_SINGLE_CALL_CHARS:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            newline_pos = text.rfind("\n", start, end)
            if newline_pos > start + max_chars // 2:
                end = newline_pos
        chunks.append(text[start:end])
        start = end
    return chunks


def extract_job_offer(
    offer_path: str | Path,
    offer_id: str | None = None,
    client: genai.Client | None = None,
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

    offer = _generate_structured(prompt, JobOffer, client=client)
    if offer_id:
        offer.id = offer_id
    elif not offer.id or not offer.id.strip():
        offer.id = f"offer-{uuid.uuid4().hex[:8]}"

    return offer


def extract_job_catalog(
    catalog_path: str | Path,
    client: genai.Client | None = None,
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
        parsed = _generate_structured(prompt, JobOfferCatalog, client=client)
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
