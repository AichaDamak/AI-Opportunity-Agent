from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from google.genai import errors

from src.matching.extract_offer import extract_job_catalog, extract_job_offer


def _fake_client(response_text: str):
    client = MagicMock()
    client.models.generate_content.return_value = SimpleNamespace(text=response_text)
    return client


def test_extract_job_offer_success(tmp_path):
    offer_file = tmp_path / "offre.txt"
    offer_file.write_text("Stage Python IA chez AI Labs", encoding="utf-8")

    payload = (
        '{"id": "", "title": "Stage Python IA", "company": "AI Labs", '
        '"location": "Paris", "contract_type": "Stage", '
        '"description": "Développement IA", '
        '"required_skills": ["Python", "Docker"], "preferred_skills": ["FastAPI"]}'
    )

    offer = extract_job_offer(offer_file, client=_fake_client(payload))

    assert offer.title == "Stage Python IA"
    assert offer.company == "AI Labs"
    assert offer.required_skills == ["Python", "Docker"]
    assert offer.id.startswith("offer-")


def test_extract_job_offer_empty_document_raises(tmp_path):
    offer_file = tmp_path / "empty.txt"
    offer_file.write_text("   ", encoding="utf-8")

    with pytest.raises(ValueError, match="vide|aucun texte exploitable"):
        extract_job_offer(offer_file, client=_fake_client("{}"))


def test_extract_job_offer_quota_429_raises_runtime_error():
    client = MagicMock()
    client.models.generate_content.side_effect = errors.ClientError(
        429, {"error": {"message": "Quota exceeded"}}
    )

    with patch("src.matching.extract_offer.extract_document", return_value="Offre Python"):
        with pytest.raises(RuntimeError, match="Quota Gemini dépassé"):
            extract_job_offer("dummy.pdf", client=client)


def test_extract_job_catalog_success_and_deduplication(tmp_path):
    catalog_file = tmp_path / "catalogue.txt"
    catalog_file.write_text("Sujet 1: IA Python. Sujet 2: React Web.", encoding="utf-8")

    payload = (
        '{"offers": ['
        '{"id": "", "title": "Sujet PFE IA", "company": "LabA", '
        '"location": "", "contract_type": "PFE", "description": "NLP & Python", '
        '"required_skills": ["Python"], "preferred_skills": []},'
        '{"id": "", "title": "Sujet PFE IA", "company": "LabA", '
        '"location": "", "contract_type": "PFE", "description": "Doublon", '
        '"required_skills": ["Python"], "preferred_skills": []},'
        '{"id": "pfe-2", "title": "Sujet Web React", "company": "LabB", '
        '"location": "", "contract_type": "PFE", "description": "Frontend", '
        '"required_skills": ["React"], "preferred_skills": []}'
        "]}"
    )

    offers = extract_job_catalog(catalog_file, client=_fake_client(payload))

    assert len(offers) == 2
    assert offers[0].id.startswith("offer-")
    assert offers[1].id == "pfe-2"
