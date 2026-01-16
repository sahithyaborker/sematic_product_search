import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
dimension = 384

index = faiss.IndexFlatL2(dimension)
product_ids = []

def add_embedding(text, product_id):
    embedding = model.encode([text])
    index.add(np.array(embedding).astype("float32"))
    product_ids.append(product_id)

def search_embedding(query, top_k=5):
    if index.ntotal == 0:
        return []

    query_vec = model.encode([query])
    k = min(top_k, index.ntotal)

    distances, indices = index.search(
        np.array(query_vec).astype("float32"), k
    )

    return [product_ids[i] for i in indices[0] if i < len(product_ids)]

