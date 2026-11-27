import numpy as np

def cosine_similarity(A, B):
    dot_product = np.dot(A, B)

    norm_A = np.linalg.norm(A)
    norm_B = np.linalg.norm(B)

    if norm_A == 0 or norm_B == 0:
        return 0.0

    similarity = dot_product / (norm_A * norm_B)

    return similarity


if __name__ == "__main__":
    A = np.array([1, 2])
    B = np.array([2, 1])
    result = cosine_similarity(A, B)
    print(result)