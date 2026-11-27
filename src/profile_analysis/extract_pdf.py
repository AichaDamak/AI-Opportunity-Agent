
import pymupdf
from pathlib import Path

def extract_text_from_pdf(pdf_path):
    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {pdf_path}")

    try:
        with pymupdf.open(pdf_path) as doc:
            if len(doc) == 0:
                raise ValueError("Le PDF ne contient aucune page.")

            full_text = ""

            for page in doc:
                full_text += page.get_text() + "\n"


            return full_text

    except pymupdf.FileDataError as e:
        raise ValueError(f"PDF invalide ou endommagé : {e}") from e
