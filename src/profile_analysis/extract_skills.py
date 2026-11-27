
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from .document_extractor import extract_document
from .extraction_schema import ExtractedSkills


print("ETAPE 1 : Chargement de la configuration...")

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Clé API Gemini introuvable.")

client = genai.Client(api_key=api_key)

print("ETAPE 1 : OK")


print("ETAPE 2 : Extraction du PDF...")

cv_path = "data/cvs/Software & QA-CV-Wassim Abdelhedi.pdf"
cv_text = extract_document(cv_path)

print("ETAPE 2 : OK")
print("Nombre de caractères extraits :", len(cv_text))


print("ETAPE 3 : Préparation du prompt...")

prompt = f"""
Tu es un assistant spécialisé dans l'analyse de CV.

Extrais les compétences techniques du CV suivant.

Organise-les dans ces catégories :
- programming_languages
- frameworks_libraries
- databases
- technical_domains

Règles :
- Extraire uniquement les compétences explicitement mentionnées.
- Ne rien inventer ni déduire.
- Éviter les doublons.
- Laisser les catégories vides si aucune compétence n'est mentionnée.

CV :
{cv_text}
"""

print("ETAPE 3 : OK")


print("ETAPE 4 : Envoi de la requête à Gemini...")

response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents=prompt,
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ExtractedSkills
    )
)

print("ETAPE 4 : Réponse reçue !")


print("ETAPE 5 : Validation avec Pydantic...")

skills = ExtractedSkills.model_validate_json(response.text)

print("ETAPE 5 : OK")


print("\nRésultat JSON :")
print(skills.model_dump_json(indent=4))
