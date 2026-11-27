import json
from src.profile_analysis.candidate_schema import CandidateProfile


def test_validate_full_profile_from_json():
    fake_response = {
        "name": "Candidate Test",
        "email": "candidate@example.com",
        "phone": "",
        "location": "Sfax, Tunisia",
        "education": [
            {
                "degree": "Engineering Degree",
                "specialty": "Electronic Communication Systems",
                "institution": "ENET'Com",
                "start_date": "2024",
                "end_date": "2027"
            }
        ],
        "technical_skills": ["Python", "C++", "Machine Learning", "Flask"],
        "soft_skills": ["Communication", "Teamwork"],
        "experience": [
            {
                "position": "Intern",
                "company": "Orange",
                "duration": "2 months",
                "description": "Automated acceptance report generation",
                "technologies": ["Python", "Jenkins", "Jira"]
            }
        ],
        "projects": [
            {
                "name": "IoT Water Quality Monitoring",
                "description": "Water quality monitoring system",
                "role": "Dashboard development and data analysis",
                "technologies": ["Python", "Flask", "MongoDB"]
            }
        ],
        "certifications": [
            {"name": "Oracle Agentic AI Foundations", "issuer": "Oracle"}
        ],
        "languages": [
            {"name": "French", "level": "Advanced"}
        ]
    }

    fake_json = json.dumps(fake_response)
    profile = CandidateProfile.model_validate_json(fake_json)

    assert profile.name == "Candidate Test"
    assert profile.experience[0].company == "Orange"
    assert profile.projects[0].name == "IoT Water Quality Monitoring"
    assert "Python" in profile.technical_skills


def test_validate_incomplete_profile():
    incomplete_data = {
        "name": "Candidate Without Experience",
        "technical_skills": ["Python"]
    }

    incomplete_profile = CandidateProfile.model_validate(incomplete_data)

    assert incomplete_profile.name == "Candidate Without Experience"
    assert len(incomplete_profile.experience) == 0
    assert len(incomplete_profile.certifications) == 0
