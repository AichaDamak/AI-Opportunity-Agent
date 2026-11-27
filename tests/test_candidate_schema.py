from src.profile_analysis.candidate_schema import CandidateProfile


def test_candidate_profile_creation(candidate_data):

    profile = CandidateProfile.model_validate(candidate_data)

    assert profile.name == "Candidate Test"
    assert profile.email == "candidate@example.com"
    assert profile.technical_skills == ["Python", "C++"]

def test_incomplete_candidate_profile():

    data = {
        "name": "Candidate Without Experience",
        "technical_skills": ["Python"]
    }

    profile = CandidateProfile.model_validate(data)

    assert profile.name == "Candidate Without Experience"
    assert profile.email == ""
    assert profile.experience == []
    assert profile.certifications == []
    assert profile.projects == []

import pytest
from pydantic import ValidationError


def test_invalid_candidate_profile():

    data = {
        "name": "Candidate Test",
        "technical_skills": "Python"
    }

    with pytest.raises(ValidationError):
        CandidateProfile.model_validate(data)

@pytest.fixture
def candidate_data():
    return {
        "name": "Candidate Test",
        "email": "candidate@example.com",
        "technical_skills": ["Python", "C++"]
    }