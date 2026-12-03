# 🎯 AI Opportunity Agent

Application intelligente basée sur l'IA générative, les embeddings, la recherche sémantique, le RAG et les agents IA (LangChain & LangGraph) pour analyser des CVs, recommander des offres ou des sujets de stage/PFE et accompagner un candidat dans sa recherche d'opportunités.

## ✨ Fonctionnalités

1. **Analyse de CV multi-formats** : extraction depuis PDF numérique, PDF scanné (OCR Tesseract), image (`PNG`, `JPG`, `JPEG`) ou fichier texte (`TXT`), puis structuration automatique avec Pydantic (`CandidateProfile`).
2. **Import d'offres & catalogues complets** : ajout manuel, import de fichiers d'offres individuelles ou extraction complète d'un catalogue PFE/stages en PDF avec classement automatique des meilleurs sujets pour le profil du candidat.
3. **Base vectorielle & Persistance** : stockage structuré dans **SQLite** et indexation vectorielle dans **ChromaDB** avec embeddings locaux (`SentenceTransformers`).
4. **Pipeline RAG hybride** : découpage en chunks, recherche hybride (sémantique + mots-clés + *reranking*) et génération de réponses fidèles aux sources.
5. **Matching intelligent & Skill Gap** : score composite (similarité cosinus + adéquation des compétences), liste des compétences acquises/manquantes et recommandations personnalisées.
6. **Assistant Agent IA (LangGraph)** : boucle ReAct avec mémoire conversationnelle (`MemorySaver`) et outils dédiés (`get_candidate_profile`, `analyze_cv`, `search_offers`, `match_candidate_to_offers`, `ask_offers_rag`).
7. **Support multi-LLM (Groq & Gemini)** : sélection simple du fournisseur via `.env` (`LLM_PROVIDER=groq` ou `gemini`).

## 🗂️ Architecture du projet

```text
src/
├── llm_provider.py        # Fournisseur LLM centralisé (Groq / Gemini)
├── profile_analysis/      # Extraction PDF/OCR et structuration du CV
├── vectordb/              # Stockage vectoriel ChromaDB
├── rag/                   # Chunking et pipeline RAG hybride
├── matching/              # Extraction d'offres/catalogues, similarité & Skill Gap
├── agent/                 # Outils LangChain et agent LangGraph
└── app/                   # Base SQLite, API FastAPI et interface Streamlit
tests/                     # Suite de tests unitaires et d'intégration (pytest)
```

## ⚙️ Installation

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Configuration (`.env`)

Créez un fichier `.env` à la racine du projet :

```env
# Choisir "groq" (recommandé pour la rapidité) ou "gemini"
LLM_PROVIDER=groq
GROQ_API_KEY=votre_cle_groq

# Optionnel : clé Gemini pour basculer sur LLM_PROVIDER=gemini
GEMINI_API_KEY=votre_cle_gemini
```

*(Pour l'OCR des images et PDF scannés sur Windows, vérifiez que Tesseract OCR est installé.)*

## 🚀 Lancer l'application

Ouvrez **deux terminaux** à la racine du projet (`d:\AI-Opportunity-Agent`) :

**Terminal 1 — API Backend (FastAPI) :**
```powershell
.\venv\Scripts\python.exe -m uvicorn src.app.api:create_app --factory --reload --port 8000
```
Documentation interactive Swagger : `http://127.0.0.1:8000/docs`

**Terminal 2 — Interface Web (Streamlit) :**
```powershell
.\venv\Scripts\python.exe -m streamlit run src\app\streamlit_app.py
```
Interface accessible sur : `http://localhost:8501`

## 🧪 Lancer les tests

```powershell
.\venv\Scripts\python.exe -m pytest tests/ -v
```
