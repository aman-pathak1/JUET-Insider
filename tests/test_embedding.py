
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "BAAI/bge-m3"
)

texts = [
    "JUET registration date for first year students",
    "JUET library facilities and services",
    "Odd semester academic schedule"
]

embeddings = model.encode(
    texts,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Embedding shape:", embeddings.shape)
print("Vector dimension:", embeddings.shape[1])
print("First vector sample:", embeddings[0][:10])
