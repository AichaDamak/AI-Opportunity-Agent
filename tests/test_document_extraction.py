import pytest
from src.profile_analysis.clean_text import clean_text
from src.profile_analysis.document_extractor import extract_document
from src.profile_analysis.input_handler import extract_from_file, process_text


def test_clean_text():
    raw = "  Bonjour   le   monde \n\n  Python   IA  "
    assert clean_text(raw) == "Bonjour le monde\nPython IA"


def test_process_text_valid():
    result = process_text("  Python   et   Machine Learning \n\n ")
    assert result == "Python et Machine Learning"


def test_process_text_empty_raises():
    with pytest.raises(ValueError, match="vide"):
        process_text("   ")


def test_process_text_invalid_type_raises():
    with pytest.raises(TypeError):
        process_text(123)


def test_extract_document_txt(tmp_path):
    file_path = tmp_path / "cv.txt"
    file_path.write_text("Compétences :   Python,  SQL\n\n\nIA", encoding="utf-8")

    result = extract_document(file_path)
    assert result == "Compétences : Python, SQL\nIA"


def test_extract_from_file_txt(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Stage en intelligence artificielle", encoding="utf-8")

    assert extract_from_file(file_path) == "Stage en intelligence artificielle"


def test_extract_document_missing_file():
    with pytest.raises(FileNotFoundError):
        extract_document("fichier_inexistant.pdf")


def test_extract_document_unsupported_format(tmp_path):
    file_path = tmp_path / "cv.docx"
    file_path.write_text("contenu", encoding="utf-8")

    with pytest.raises(ValueError, match="Format non supporté"):
        extract_document(file_path)


def test_extract_document_real_pdf():
    text = extract_document("data/cvs/CV_TEST_1.pdf")
    assert len(text.strip()) > 0
