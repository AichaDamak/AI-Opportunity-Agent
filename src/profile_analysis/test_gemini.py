
import os
from dotenv import load_dotenv
from google import genai

# Charger les variables du fichier .env
load_dotenv()

# Récupérer la clé API
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Clé API Gemini introuvable.")

# Créer le client Gemini
client = genai.Client(api_key=api_key)

# Préparer le prompt pour l'analyse du CV
prompt = """
Tu es un assistant spécialisé dans l'analyse de CV.

TÂCHE :
Extraire les compétences techniques du CV fourni.

CATÉGORIES :
- programming_languages : langages de programmation
- frameworks_libraries : frameworks et bibliothèques
- databases : bases de données
- technical_domains : domaines et concepts techniques

CONTRAINTES :
- Extraire uniquement les compétences explicitement mentionnées.
- Ne pas inventer ou déduire de nouvelles compétences.
- Ne pas ajouter de compétences absentes du CV.
- Éviter les doublons.
- Si une catégorie ne contient aucune compétence, laisser une liste vide.

FORMAT ATTENDU :
Présenter les résultats par catégorie, sous forme de listes.

CV :
Élève ingénieur en Génie des Systèmes Électroniques de Communication.
Maîtrise Python, C++, SQL et Machine Learning.
Expérience en développement d'un système IoT avec Flask, MongoDB et XGBoost.
"""

# Envoyer une requête au modèle
response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents = prompt,
)
# Afficher la réponse
print(response.text)
