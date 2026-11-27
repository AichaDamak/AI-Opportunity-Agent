
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import errors

from .document_extractor import extract_document
from .candidate_schema import CandidateProfile


# 1. Configuration de Gemini
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Clé API Gemini introuvable.")

client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.5-flash"


def extract_candidate_profile(cv_path):

    # 2. Extraire le texte du CV
    cv_text = extract_document(cv_path)

    if not cv_text.strip():
        raise ValueError("Le CV ne contient aucun texte exploitable.")

    # 3. Préparer le prompt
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

    # 4. Envoyer la requête à Gemini
    try:
        print(f"Modèle utilisé : {MODEL_NAME}")

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CandidateProfile
            )
        )

    except errors.ClientError as e:
        if e.code == 429:
            raise RuntimeError(
                "Quota Gemini dépassé. Consulte ton tableau de bord "
                "et réessaie après la réinitialisation du quota."
            ) from e
        raise

    except errors.ServerError as e:
        raise RuntimeError(
            "Le serveur Gemini rencontre un problème temporaire. "
            "Réessaie plus tard."
        ) from e

    # 5. Vérifier la réponse
    if not response.text:
        raise ValueError("Gemini n'a retourné aucun contenu.")

    # 6. Valider la réponse avec Pydantic
    profile = CandidateProfile.model_validate_json(response.text)

    return profile
