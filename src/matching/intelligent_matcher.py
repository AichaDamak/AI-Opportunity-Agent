import json
import os
from typing import Any

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from src.profile_analysis.candidate_schema import CandidateProfile
from .cosine_similarity import cosine_similarity
from .offer_schema import JobOffer, MatchResult

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "gemini-3.5-flash"


class _LLMRecommendations(BaseModel):
    recommendations: list[str] = Field(default_factory=list)


def _normalize_skill(skill: str) -> str:
    return " ".join(skill.strip().lower().split())


def extract_candidate_skills(profile: CandidateProfile) -> set[str]:
    """Agrège toutes les compétences du candidat (profil, expériences, projets) en minuscules."""
    raw_skills: list[str] = []
    raw_skills.extend(profile.technical_skills)
    raw_skills.extend(profile.soft_skills)

    for exp in profile.experience:
        raw_skills.extend(exp.technologies)

    for proj in profile.projects:
        raw_skills.extend(proj.technologies)

    return {_normalize_skill(s) for s in raw_skills if s and s.strip()}


def profile_to_text(profile: CandidateProfile) -> str:
    """Convertit un CandidateProfile en texte synthétique pour le calcul d'embedding."""
    parts: list[str] = []
    if profile.technical_skills:
        parts.append("Compétences techniques : " + ", ".join(profile.technical_skills))
    if profile.soft_skills:
        parts.append("Soft skills : " + ", ".join(profile.soft_skills))
    for edu in profile.education:
        edu_text = " ".join(x for x in [edu.degree, edu.specialty, edu.institution] if x)
        if edu_text:
            parts.append("Formation : " + edu_text)
    for exp in profile.experience:
        exp_techs = ", ".join(exp.technologies)
        exp_text = " ".join(x for x in [exp.position, exp.company, exp.description, exp_techs] if x)
        if exp_text:
            parts.append("Expérience : " + exp_text)
    for proj in profile.projects:
        proj_techs = ", ".join(proj.technologies)
        proj_text = " ".join(x for x in [proj.name, proj.description, proj.role, proj_techs] if x)
        if proj_text:
            parts.append("Projet : " + proj_text)
    return "\n".join(parts).strip() or profile.name or "Profil candidat"


def offer_to_text(offer: JobOffer) -> str:
    """Convertit une JobOffer en texte synthétique pour le calcul d'embedding."""
    parts = [offer.title]
    if offer.company:
        parts.append(f"Entreprise : {offer.company}")
    if offer.contract_type:
        parts.append(f"Contrat : {offer.contract_type}")
    if offer.description:
        parts.append(offer.description)
    if offer.required_skills:
        parts.append("Compétences requises : " + ", ".join(offer.required_skills))
    if offer.preferred_skills:
        parts.append("Compétences appréciées : " + ", ".join(offer.preferred_skills))
    return "\n".join(parts)


class IntelligentMatcher:
    """Moteur de matching intelligent : score composite, Skill Gap Analysis et recommandations."""

    def __init__(
        self,
        embedding_model: Any | None = None,
        llm_client: Any | None = None,
        semantic_weight: float = 0.4,
        llm_model_name: str = DEFAULT_LLM_MODEL,
    ) -> None:
        if not 0.0 <= semantic_weight <= 1.0:
            raise ValueError("semantic_weight doit être compris entre 0.0 et 1.0.")
        self._embedding_model = embedding_model
        self._llm_client = llm_client
        self.semantic_weight = semantic_weight
        self.llm_model_name = llm_model_name

    def _get_embedding_model(self) -> Any:
        if self._embedding_model is None:
            self._embedding_model = SentenceTransformer(DEFAULT_EMBEDDING_MODEL)
        return self._embedding_model

    def _get_llm_client(self) -> Any:
        if self._llm_client is None:
            load_dotenv()
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("Clé API Gemini introuvable.")
            self._llm_client = genai.Client(api_key=api_key)
        return self._llm_client

    def _compute_semantic_score(self, candidate_text: str, offer_text: str) -> float:
        vectors = self._get_embedding_model().encode([candidate_text, offer_text])
        vec_a = np.asarray(vectors[0], dtype=float)
        vec_b = np.asarray(vectors[1], dtype=float)
        raw_score = float(cosine_similarity(vec_a, vec_b))
        # On borne le score entre 0.0 et 1.0 pour garantir un score composite propre
        return round(max(0.0, min(1.0, raw_score)), 4)

    @staticmethod
    def analyze_skill_gap(
        candidate_skills: set[str],
        offer: JobOffer,
    ) -> tuple[list[str], list[str], list[str], float]:
        """Compare les compétences du candidat avec celles de l'offre."""
        matched: list[str] = []
        missing_required: list[str] = []
        missing_preferred: list[str] = []

        for skill in offer.required_skills:
            if _normalize_skill(skill) in candidate_skills:
                matched.append(skill)
            else:
                missing_required.append(skill)

        matched_preferred_count = 0
        for skill in offer.preferred_skills:
            if _normalize_skill(skill) in candidate_skills:
                if skill not in matched:
                    matched.append(skill)
                matched_preferred_count += 1
            else:
                missing_preferred.append(skill)

        if offer.required_skills:
            required_ratio = (len(offer.required_skills) - len(missing_required)) / len(offer.required_skills)
            if offer.preferred_skills:
                preferred_ratio = matched_preferred_count / len(offer.preferred_skills)
                skill_score = 0.85 * required_ratio + 0.15 * preferred_ratio
            else:
                skill_score = required_ratio
        elif offer.preferred_skills:
            skill_score = matched_preferred_count / len(offer.preferred_skills)
        else:
            skill_score = 0.0

        return matched, missing_required, missing_preferred, round(skill_score, 4)

    @staticmethod
    def build_local_recommendations(
        offer: JobOffer,
        matched_skills: list[str],
        missing_skills: list[str],
        missing_preferred: list[str],
    ) -> list[str]:
        """Génère des recommandations déterministes locales sans appel API."""
        recs: list[str] = []

        if missing_skills:
            recs.append(
                f"Compétence(s) prioritaire(s) à acquérir pour '{offer.title}' : {', '.join(missing_skills)}."
            )
        else:
            recs.append(
                f"Excellent alignement : tu possèdes toutes les compétences requises pour '{offer.title}'."
            )

        if matched_skills:
            recs.append(
                f"Mets en avant tes atouts clés dans ton CV/entretien : {', '.join(matched_skills)}."
            )

        if missing_preferred:
            recs.append(
                f"Compétence(s) bonus pour te démarquer : {', '.join(missing_preferred)}."
            )

        return recs

    def _build_llm_recommendations(
        self,
        profile: CandidateProfile,
        offer: JobOffer,
        matched_skills: list[str],
        missing_skills: list[str],
    ) -> list[str]:
        prompt = f"""Tu es un coach carrière IA.
Donne 2 à 3 recommandations courtes, concrètes et personnalisées pour ce candidat face à cette offre.
N'invente aucune compétence ni expérience.

Offre : {offer.title} ({offer.company})
Compétences déjà maîtrisées par le candidat : {', '.join(matched_skills) or 'Aucune détectée'}
Compétences manquantes : {', '.join(missing_skills) or 'Aucune'}
Projets du candidat : {', '.join(p.name for p in profile.projects) or 'Non renseignés'}
"""
        client = self._get_llm_client()
        try:
            response = client.models.generate_content(
                model=self.llm_model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_LLMRecommendations,
                ),
            )
        except errors.ClientError as e:
            if e.code == 429:
                raise RuntimeError(
                    "Quota Gemini dépassé. Réessaie après la réinitialisation du quota."
                ) from e
            raise
        except errors.ServerError as e:
            raise RuntimeError(
                "Le serveur Gemini rencontre un problème temporaire. Réessaie plus tard."
            ) from e

        if not response.text:
            raise ValueError("Gemini n'a retourné aucun contenu.")

        parsed = _LLMRecommendations.model_validate_json(response.text)
        return parsed.recommendations

    def match_offer(
        self,
        profile: CandidateProfile,
        offer: JobOffer,
        use_llm: bool = False,
    ) -> MatchResult:
        """Évalue la compatibilité complète entre un profil candidat et une offre."""
        candidate_text = profile_to_text(profile)
        offer_text = offer_to_text(offer)
        semantic_score = self._compute_semantic_score(candidate_text, offer_text)

        candidate_skills = extract_candidate_skills(profile)
        matched, missing_req, missing_pref, skill_score = self.analyze_skill_gap(
            candidate_skills, offer
        )

        # Si l'offre ne liste aucune compétence structurée, on s'appuie sur le score sémantique
        if not offer.required_skills and not offer.preferred_skills:
            skill_score = semantic_score

        composite = (
            self.semantic_weight * semantic_score
            + (1.0 - self.semantic_weight) * skill_score
        )
        composite = round(max(0.0, min(1.0, composite)), 4)

        if use_llm:
            recommendations = self._build_llm_recommendations(
                profile, offer, matched, missing_req
            )
        else:
            recommendations = self.build_local_recommendations(
                offer, matched, missing_req, missing_pref
            )

        return MatchResult(
            offer_id=offer.id,
            title=offer.title,
            company=offer.company,
            composite_score=composite,
            score_percent=round(composite * 100, 1),
            semantic_score=semantic_score,
            skill_match_score=skill_score,
            matched_skills=matched,
            missing_skills=missing_req,
            missing_preferred_skills=missing_pref,
            recommendations=recommendations,
        )

    def rank_offers(
        self,
        profile: CandidateProfile,
        offers: list[JobOffer],
        top_k: int | None = None,
        use_llm: bool = False,
    ) -> list[MatchResult]:
        """Classe les offres par score composite décroissant."""
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k doit être strictement positif.")

        results = [
            self.match_offer(profile=profile, offer=offer, use_llm=use_llm)
            for offer in offers
        ]
        results.sort(
            key=lambda r: (r.composite_score, r.skill_match_score),
            reverse=True,
        )
        return results[:top_k] if top_k is not None else results
