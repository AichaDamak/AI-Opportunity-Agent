from pathlib import Path
from .extract_txt import extract_text_from_txt
from .extract_pdf import extract_text_from_pdf
from .extract_image import extract_text_from_image
from .ocr_pdf import ocr_pdf
from .clean_text import clean_text


def extract_document(file_path):

    file_path = Path(file_path)

    # Vérifier si le fichier existe
    if not file_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {file_path}")

    # Identifier l'extension du fichier
    extension = file_path.suffix.lower()

    # Extraire le texte selon le type de document
    if extension == ".pdf":
        text = extract_text_from_pdf(file_path)

        if not text.strip():
            text = ocr_pdf(file_path)

    elif extension in [".png", ".jpg", ".jpeg"]:
        text = extract_text_from_image(file_path)

    elif extension == ".txt":
        text = extract_text_from_txt(file_path)

    else:
        raise ValueError(f"Format non supporté : {extension}")

    # Nettoyer le texte
    text = clean_text(text)

    # Vérifier que du texte a été obtenu
    if not text:
        raise ValueError("Aucun texte exploitable n'a été extrait.")

    # Retourner le texte final
    return text