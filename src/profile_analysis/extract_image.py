
from PIL import Image
from .ocr_config import pytesseract
from pathlib import Path
pytesseract.pytesseract.tesseract_cmd = r"D:\Tesseract-OCR\tesseract.exe"

def extract_text_from_image(image_path):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    try:
        with Image.open(image_path) as image:
            text = pytesseract.image_to_string(
                image,
                lang="fra+eng"
            )

    except pytesseract.TesseractNotFoundError as e:
        raise RuntimeError("Tesseract est introuvable.") from e

    except (OSError, pytesseract.TesseractError) as e:
        raise ValueError(f"Erreur OCR : {e}") from e

    if not text.strip():
        raise ValueError("Aucun texte reconnu dans l'image.")

    return text
