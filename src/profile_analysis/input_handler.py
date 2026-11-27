from .document_extractor import extract_document
from .clean_text import clean_text


def extract_from_file(file_path):

    text = extract_document(file_path)

    return text


def process_text(text):

    if not isinstance(text, str):
        raise TypeError("Le contenu doit être une chaîne de caractères.")

    if not text.strip():
        raise ValueError("Le texte fourni est vide.")

    cleaned_text = clean_text(text)

    return cleaned_text