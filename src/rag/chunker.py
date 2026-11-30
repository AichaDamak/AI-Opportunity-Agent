def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """Découpe un texte en morceaux (chunks) avec chevauchement (overlap)."""
    if not isinstance(text, str):
        raise TypeError("Le texte doit être une chaîne de caractères.")
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être strictement positif.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap doit être compris entre 0 et chunk_size - 1.")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = chunk_size - overlap
    start = 0

    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start += step

    return chunks
