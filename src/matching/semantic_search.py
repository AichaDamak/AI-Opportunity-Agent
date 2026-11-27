
from sentence_transformers import SentenceTransformer
from .cosine_similarity import cosine_similarity

# 1. Charger le modèle
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Définir le profil du candidat
candidate = """
Je suis étudiant en génie informatique.
Je maîtrise Python, le Machine Learning,
l'intelligence artificielle et le traitement des données.
"""

# 3. Définir les offres
job_offers = [
    "Stage en intelligence artificielle et Machine Learning avec Python.",
    "Stage en développement web avec React et Django.",
    "Stage en analyse de données et visualisation avec Python."
]

# 4. Générer les embeddings
candidate_embedding = model.encode(candidate)
offers_embeddings = model.encode(job_offers)

# 5. Calculer les scores
results = []

for i, offer_embedding in enumerate(offers_embeddings):

    score = cosine_similarity(
        candidate_embedding,
        offer_embedding
    )

    results.append((i, score))

# 6. Trier les offres par score décroissant
ranked_results = sorted(
    results,
    key=lambda x: x[1],
    reverse=True
)

# 7. Afficher le classement
print("\n===== CLASSEMENT DES OFFRES =====")

for rank, (index, score) in enumerate(ranked_results, start=1):

    print(f"\nRang : {rank}")
    print(f"Offre : {job_offers[index]}")
    print(f"Score : {score:.4f}")
