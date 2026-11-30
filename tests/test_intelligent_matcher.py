from types import SimpleNamespace
import pytest
from google.genai import errors

from src.matching import IntelligentMatcher, JobOffer, MatchResult
from src.profile_analysis.candidate_schema import (
    CandidateProfile,
    Experience,
    Project,
)


class FakeEmbeddingModel:
    """Modèle d'embeddings déterministe pour tester le matching intelligent en local."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            t = text.lower()
            vec = [
                1.0 if any(k in t for k in ("python", "machine learning", "ia", "docker")) else 0.0,
                1.0 if any(k in t for k in ("react", "typescript", "frontend", "css")) else 0.0,
                1.0 if any(k in t for k in ("sql", "mongodb", "data")) else 0.0,
            ]
            if sum(vec) == 0.0:
                vec = [0.1, 0.1, 0.1]
            vectors.append(vec)
        return vectors


def _sample_candidate() -> CandidateProfile:
    return CandidateProfile(
        name="Aicha",
        technical_skills=["Python", "Machine Learning"],
        soft_skills=["Teamwork"],
        experience=[
            Experience(
                position="Intern",
                company="Orange",
                technologies=["Jenkins"],
            )
        ],
        projects=[
            Project(
                name="IoT Water Monitoring",
                technologies=["Flask", "MongoDB"],
            )
        ],
    )


def test_skill_gap_aggregates_experience_and_projects():
    candidate = _sample_candidate()
    offer = JobOffer(
        id="offer-ai",
        title="Stage IA & Backend",
        company="AI Labs",
        description="Développement d'API IA avec Python, Flask, MongoDB et Docker.",
        required_skills=["python", "Flask", "MongoDB", "Docker"],
        preferred_skills=["Kubernetes"],
    )

    matcher = IntelligentMatcher(embedding_model=FakeEmbeddingModel())
    result = matcher.match_offer(candidate, offer)

    assert isinstance(result, MatchResult)
    assert result.matched_skills == ["python", "Flask", "MongoDB"]
    assert result.missing_skills == ["Docker"]
    assert result.missing_preferred_skills == ["Kubernetes"]
    assert result.skill_match_score == pytest.approx(0.85 * (3 / 4), abs=1e-4)
    assert any("Docker" in rec for rec in result.recommendations)


def test_rank_offers_orders_best_match_first():
    candidate = _sample_candidate()
    offers = [
        JobOffer(
            id="offer-web",
            title="Développeur Frontend React",
            company="WebCorp",
            description="Création d'interfaces React TypeScript CSS.",
            required_skills=["React", "TypeScript", "CSS"],
        ),
        JobOffer(
            id="offer-ai",
            title="Stage Machine Learning Python",
            company="AI Labs",
            description="Modèles ML en Python avec MongoDB.",
            required_skills=["Python", "Machine Learning", "MongoDB"],
        ),
        JobOffer(
            id="offer-partial",
            title="Stage Data Python",
            company="DataFlow",
            description="Scripts Python et SQL.",
            required_skills=["Python", "SQL"],
        ),
    ]

    matcher = IntelligentMatcher(embedding_model=FakeEmbeddingModel())
    ranked = matcher.rank_offers(candidate, offers, top_k=2)

    assert len(ranked) == 2
    assert ranked[0].offer_id == "offer-ai"
    assert ranked[0].composite_score > ranked[1].composite_score
    assert ranked[0].missing_skills == []
    assert any("Excellent alignement" in r for r in ranked[0].recommendations)


def test_match_offer_without_listed_skills_uses_semantic_score():
    candidate = _sample_candidate()
    offer = JobOffer(
        id="offer-generic",
        title="Stage IA",
        description="Projet de Machine Learning en Python.",
    )

    matcher = IntelligentMatcher(embedding_model=FakeEmbeddingModel())
    result = matcher.match_offer(candidate, offer)

    assert result.skill_match_score == result.semantic_score
    assert result.composite_score == pytest.approx(result.semantic_score, abs=1e-4)


def test_llm_recommendations_mocked_and_quota_429():
    candidate = _sample_candidate()
    offer = JobOffer(
        id="offer-ai",
        title="Stage IA",
        company="AI Labs",
        required_skills=["Python", "Docker"],
    )

    fake_llm = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(
                text='{"recommendations": ["Suivre un mini-projet Docker.", "Valoriser Flask dans le CV."]}'
            )
        )
    )
    matcher = IntelligentMatcher(
        embedding_model=FakeEmbeddingModel(),
        llm_client=fake_llm,
    )
    result = matcher.match_offer(candidate, offer, use_llm=True)
    assert len(result.recommendations) == 2
    assert "Docker" in result.recommendations[0]

    def raise_429(**kwargs):
        raise errors.ClientError(429, {"error": {"message": "Quota exceeded"}})

    broken_llm = SimpleNamespace(models=SimpleNamespace(generate_content=raise_429))
    broken_matcher = IntelligentMatcher(
        embedding_model=FakeEmbeddingModel(),
        llm_client=broken_llm,
    )
    with pytest.raises(RuntimeError, match="Quota Gemini dépassé"):
        broken_matcher.match_offer(candidate, offer, use_llm=True)


def test_validation_errors():
    with pytest.raises(ValueError):
        IntelligentMatcher(semantic_weight=1.5)

    matcher = IntelligentMatcher(embedding_model=FakeEmbeddingModel())
    with pytest.raises(ValueError):
        matcher.rank_offers(_sample_candidate(), [], top_k=0)
