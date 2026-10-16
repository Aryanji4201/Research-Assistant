from sentence_transformers import SentenceTransformer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load pretrained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [
    "Machine learning is a subset of artificial intelligence.",
    "Deep learning uses neural networks to learn patterns.",
    "Pizza is a popular food around the world."
]

embeddings = model.encode(texts)

print("Number of texts:", len(texts))
print("Embedding shape:", embeddings.shape)

for i, embedding in enumerate(embeddings):
    print(f"\nText {i + 1}:")
    print(texts[i])
    print("First 10 values:")
    print(embedding[:10])

## separation something happened
model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [
    "Machine learning is a subset of artificial intelligence.",
    "ML is a branch of artificial intelligence.",
    "Pizza is a popular food around the world."
]

embeddings = model.encode(texts)

similarity = cosine_similarity(embeddings)

print("\n===== SIMILARITY MATRIX =====")

for row in similarity:
    print([round(value, 3) for value in row])