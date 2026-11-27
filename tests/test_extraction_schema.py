from src.profile_analysis.extraction_schema import ExtractedSkills


def test_extracted_skills_validation():
    data = {
        "programming_languages": ["Python", "C++", "SQL"],
        "frameworks_libraries": ["Flask", "XGBoost"],
        "databases": ["MongoDB"],
        "technical_domains": ["Machine Learning", "IoT"]
    }

    skills = ExtractedSkills.model_validate(data)

    assert skills.programming_languages == ["Python", "C++", "SQL"]
    assert skills.frameworks_libraries == ["Flask", "XGBoost"]
    assert skills.databases == ["MongoDB"]
    assert skills.technical_domains == ["Machine Learning", "IoT"]


def test_extracted_skills_defaults():
    skills = ExtractedSkills()

    assert skills.programming_languages == []
    assert skills.frameworks_libraries == []
    assert skills.databases == []
    assert skills.technical_domains == []
