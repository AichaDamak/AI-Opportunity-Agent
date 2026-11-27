import pytest
from src.profile_analysis.extract_candidate_profile import extract_candidate_profile


@pytest.mark.skip(reason="Test d'intégration réel Gemini API (désactivé par défaut pour éviter les erreurs de quota 429)")
def test_extract_candidate_profile_real():
    cv_path = "data/cvs/CV_TEST_1.pdf"
    profile = extract_candidate_profile(cv_path)

    assert profile.name != ""
    assert isinstance(profile.technical_skills, list)
