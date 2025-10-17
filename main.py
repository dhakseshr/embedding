from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from openai import OpenAI
import numpy as np

# Initialize FastAPI app
app = FastAPI(title="InfoCore Similarity API")

# Enable CORS (allow all origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)

# Request body model
class SimilarityRequest(BaseModel):
    docs: List[str]
    query: str

# Initialize OpenAI client
client = OpenAI()

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

@app.post("/similarity")
async def compute_similarity(payload: SimilarityRequest):
    docs = payload.docs
    query = payload.query

    # Step 1: Generate embeddings
    all_texts = docs + [query]
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=all_texts
    )

    # Separate document embeddings and query embedding
    embeddings = [np.array(item.embedding) for item in response.data]
    doc_embeddings = embeddings[:-1]
    query_embedding = embeddings[-1]

    # Step 2: Compute cosine similarity for each document
    similarities = [
        cosine_similarity(query_embedding, emb) for emb in doc_embeddings
    ]

    # Step 3: Sort docs by similarity (descending)
    ranked_docs = [
        doc for _, doc in sorted(zip(similarities, docs), key=lambda x: x[0], reverse=True)
    ]

    # Step 4: Return top 3 matches
    top_matches = ranked_docs[:3]

    return {"matches": top_matches}
