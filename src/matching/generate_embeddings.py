from sentence_transformers import SentenceTransformer

# 1. Charger le modèle pré-entraîné
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Définir plusieurs textes
texts = [
    "Je cherche un stage en intelligence artificielle.",
    "Développement d'applications avec Python et Django.",
    "Stage en marketing et communication."
]

# 3. Générer les embeddings
embeddings = model.encode(texts)

# 4. Afficher les résultats
print("Nombre de textes :", len(texts))
print("Dimensions des embeddings :", embeddings.shape)
print("Premier embedding :", embeddings[0])