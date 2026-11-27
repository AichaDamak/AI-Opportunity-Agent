from pathlib import Path


def extract_text_from_txt(file_path):

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {file_path}")

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

    except UnicodeDecodeError:
        raise ValueError("Impossible de lire le fichier avec l'encodage UTF-8.")

    if not text.strip():
        raise ValueError("Le fichier texte est vide.")

    return text