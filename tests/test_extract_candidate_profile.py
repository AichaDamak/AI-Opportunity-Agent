from types import SimpleNamespace
from pydantic import ValidationError
import pytest
from google.genai import errors

import src.profile_analysis.extract_candidate_profile as profile_module
from src.profile_analysis.candidate_schema import CandidateProfile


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