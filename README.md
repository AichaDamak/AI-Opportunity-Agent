# AI Opportunity Agent

Application intelligente basée sur l'IA générative, les embeddings, la recherche sémantique, le RAG et les agents IA pour accompagner un candidat dans sa recherche de stage ou d'emploi.

## Fonctionnalités prévues

1. Extraire le texte d'un CV (PDF numérique, PDF scanné via OCR, image, TXT).
2. Structurer le profil du candidat avec Pydantic et Gemini API.
3. Générer des embeddings et rechercher des offres par similarité sémantique.
4. Indexer et interroger les offres via une base vectorielle (ChromaDB) et un pipeline RAG.
5. Calculer un score de matching intelligent, identifier les compétences manquantes (Skill Gap) et générer des recommandations.
6. Dialoguer avec un agent IA via FastAPI et Streamlit.

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Configurer la clé API Gemini dans un fichier `.env` à la racine :

```env
GEMINI_API_KEY=votre_cle_api
```

## Lancer les tests

```bash
python -m pytest tests/ -v
```
