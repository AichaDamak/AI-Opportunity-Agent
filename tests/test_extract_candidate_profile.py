from types import SimpleNamespace
from pydantic import ValidationError
import pytest
from google.genai import errors

import src.profile_analysis.extract_candidate_profile as profile_module
from src.profile_analysis.candidate_schema import CandidateProfile


@pytest.fixture(autouse=True)
def _force_gemini_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")


def test_empty_cv(monkeypatch):

    monkeypatch.setattr(
        profile_module,
        "extract_document",
        lambda cv_path: "   "
    )

    with pytest.raises(ValueError, match="aucun texte exploitable"):
        profile_module.extract_candidate_profile("empty_cv.pdf")


def test_extract_candidate_profile(monkeypatch):

    # 1. Simuler l'extraction du texte du CV
    fake_cv_text = """
    Candidate: Aicha
    Skills: Python, C++, Machine Learning
    """

    monkeypatch.setattr(
        profile_module,
        "extract_document",
        lambda cv_path: fake_cv_text
    )

    # 2. Simuler la réponse de Gemini
    fake_response = SimpleNamespace(
        text='{"name": "Aicha", "technical_skills": ["Python", "C++", "Machine Learning"]}'
    )

    monkeypatch.setattr(
        profile_module.client.models,
        "generate_content",
        lambda **kwargs: fake_response
    )

    # 3. Appeler notre véritable fonction
    profile = profile_module.extract_candidate_profile("fake_cv.pdf")

    # 4. Vérifier le résultat
    assert isinstance(profile, CandidateProfile)
    assert profile.name == "Aicha"
    assert profile.technical_skills == ["Python", "C++", "Machine Learning"]


def test_invalid_gemini_response(monkeypatch):

    # Simuler un CV contenant du texte
    monkeypatch.setattr(
        profile_module,
        "extract_document",
        lambda cv_path: "Some candidate information"
    )

    # Simuler une réponse JSON invalide de Gemini
    fake_response = SimpleNamespace(
        text="This is not a valid JSON"
    )

    monkeypatch.setattr(
        profile_module.client.models,
        "generate_content",
        lambda **kwargs: fake_response
    )

    # Vérifier que Pydantic détecte l'erreur
    with pytest.raises(ValidationError):
        profile_module.extract_candidate_profile("cv.pdf")


def test_gemini_quota_exceeded_429(monkeypatch):
    monkeypatch.setattr(
        profile_module,
        "extract_document",
        lambda cv_path: "CV valide avec Python"
    )

    def raise_429(**kwargs):
        raise errors.ClientError(429, {"error": {"message": "Quota exceeded"}})

    monkeypatch.setattr(
        profile_module.client.models,
        "generate_content",
        raise_429
    )

    with pytest.raises(RuntimeError, match="Quota Gemini dépassé"):
        profile_module.extract_candidate_profile("cv.pdf")


def test_gemini_other_client_error_reraised(monkeypatch):
    monkeypatch.setattr(
        profile_module,
        "extract_document",
        lambda cv_path: "CV valide avec Python"
    )

    def raise_400(**kwargs):
        raise errors.ClientError(400, {"error": {"message": "Bad request"}})

    monkeypatch.setattr(
        profile_module.client.models,
        "generate_content",
        raise_400
    )

    with pytest.raises(errors.ClientError):
        profile_module.extract_candidate_profile("cv.pdf")


def test_gemini_server_error(monkeypatch):
    monkeypatch.setattr(
        profile_module,
        "extract_document",
        lambda cv_path: "CV valide avec Python"
    )

    def raise_503(**kwargs):
        raise errors.ServerError(503, {"error": {"message": "Service unavailable"}})

    monkeypatch.setattr(
        profile_module.client.models,
        "generate_content",
        raise_503
    )

    with pytest.raises(RuntimeError, match="problème temporaire"):
        profile_module.extract_candidate_profile("cv.pdf")


def test_gemini_empty_response(monkeypatch):
    monkeypatch.setattr(
        profile_module,
        "extract_document",
        lambda cv_path: "CV valide avec Python"
    )

    monkeypatch.setattr(
        profile_module.client.models,
        "generate_content",
        lambda **kwargs: SimpleNamespace(text="")
    )

    with pytest.raises(ValueError, match="aucun contenu"):
        profile_module.extract_candidate_profile("cv.pdf")