from dataclasses import dataclass, field
from typing import Callable

from langchain_core.tools import tool

from src.matching import IntelligentMatcher, JobOffer
from src.profile_analysis.candidate_schema import CandidateProfile
from src.rag import RAGPipeline
from src.vectordb import ChromaOfferStore


@dataclass
class AgentContext:
    """État partagé utilisé par les outils de l'agent (CV, offres, RAG, ChromaDB)."""

    vector_store: ChromaOfferStore | None = None
    rag_pipeline: RAGPipeline | None = None
    matcher: IntelligentMatcher | None = None
    offers: list[JobOffer] = field(default_factory=list)
    candidate_profile: CandidateProfile | None = None
    cv_extractor: Callable[[str], CandidateProfile] | None = None


def build_agent_tools(context: AgentContext) -> list:
    """Transforme les briques du projet (Phases 4 à 8) en outils LangChain."""

    @tool
    def analyze_cv(cv_path: str) -> str:
        """Analyse un fichier CV (PDF, image ou TXT) et enregistre le profil du candidat."""
        extractor = context.cv_extractor
        if extractor is None:
            from src.profile_analysis.extract_candidate_profile import (
                extract_candidate_profile,
            )
            extractor = extract_candidate_profile

        profile = extractor(cv_path)
        context.candidate_profile = profile

        return (
            f"Profil analysé avec succès pour {profile.name or 'Candidat'}.\n"
            f"Compétences techniques : {', '.join(profile.technical_skills) or 'Aucune'}\n"
            f"Soft skills : {', '.join(profile.soft_skills) or 'Aucune'}\n"
            f"Nombre d'expériences : {len(profile.experience)}, projets : {len(profile.projects)}"
        )

    @tool
    def get_candidate_profile() -> str:
        """Retourne le profil candidat déjà analysé et enregistré en mémoire."""
        profile = context.candidate_profile
        if profile is None:
            return "Aucun profil candidat n'est encore enregistré."

        skills = profile.technical_skills or []
        soft = profile.soft_skills or []
        langs = [
            f"{l.name} ({l.level})" if l.level else l.name
            for l in (profile.languages or [])
            if l.name
        ]
        certs = [
            f"{c.name} ({c.issuer})" if c.issuer else c.name
            for c in (profile.certifications or [])
            if c.name
        ]
        exps = [
            f"{e.position} chez {e.company}".strip()
            for e in (profile.experience or [])
            if e.position or e.company
        ]
        projs = [p.name for p in (profile.projects or []) if p.name]

        return (
            f"Nom : {profile.name or 'Non précisé'}\n"
            f"Localisation : {profile.location or 'Non précisée'}\n"
            f"Compétences techniques : {', '.join(skills) or 'Aucune'}\n"
            f"Soft skills : {', '.join(soft) or 'Aucune'}\n"
            f"Certifications : {', '.join(certs) or 'Aucune'}\n"
            f"Langues : {', '.join(langs) or 'Aucune'}\n"
            f"Expériences : {', '.join(exps) or 'Aucune'}\n"
            f"Projets : {', '.join(projs) or 'Aucun'}"
        )

    @tool
    def search_offers(query: str, top_k: int = 3) -> str:
        """Recherche les offres les plus proches sémantiquement dans ChromaDB."""
        if context.vector_store is None:
            return "Aucune base vectorielle ChromaDB n'est configurée."

        results = context.vector_store.search(query=query, top_k=top_k)
        if not results:
            return "Aucune offre trouvée dans ChromaDB."

        lines = []
        for idx, item in enumerate(results, start=1):
            meta = item.get("metadata") or {}
            company = meta.get("company", "Entreprise inconnue")
            lines.append(
                f"{idx}. [{item['id']}] ({company}) - Score: {item['score']} | {item['text']}"
            )
        return "\n".join(lines)

    @tool
    def match_candidate_to_offers(top_k: int = 3) -> str:
        """Calcule le score composite, les compétences manquantes (Skill Gap) et les recommandations."""
        if context.candidate_profile is None:
            return "Aucun profil candidat chargé. Utilise d'abord analyze_cv avec le chemin du CV."
        if not context.offers:
            return "Aucune offre structurée disponible pour le matching."

        matcher = context.matcher or IntelligentMatcher()
        ranked = matcher.rank_offers(
            profile=context.candidate_profile,
            offers=context.offers,
            top_k=top_k,
        )

        lines = []
        for idx, res in enumerate(ranked, start=1):
            lines.append(
                f"{idx}. {res.title} ({res.company}) — Score global : {res.score_percent}% "
                f"(Sémantique: {res.semantic_score}, Compétences: {res.skill_match_score})\n"
                f"   Acquises : {', '.join(res.matched_skills) or 'Aucune'}\n"
                f"   Manquantes : {', '.join(res.missing_skills) or 'Aucune'}\n"
                f"   Conseil : {res.recommendations[0] if res.recommendations else ''}"
            )
        return "\n".join(lines)

    @tool
    def ask_offers_rag(question: str, top_k: int = 3) -> str:
        """Répond à une question précise sur les offres grâce au pipeline RAG."""
        if context.rag_pipeline is None:
            return "Aucun pipeline RAG n'est configuré."

        candidate_ctx = None
        if context.candidate_profile is not None:
            candidate_ctx = (
                f"Candidat : {context.candidate_profile.name}\n"
                f"Compétences : {', '.join(context.candidate_profile.technical_skills)}"
            )

        result = context.rag_pipeline.ask(
            question=question,
            top_k=top_k,
            candidate_context=candidate_ctx,
        )
        return result["answer"]

    return [
        get_candidate_profile,
        analyze_cv,
        search_offers,
        match_candidate_to_offers,
        ask_offers_rag,
    ]
