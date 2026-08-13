"""
Embedding backends.

Two implementations behind one interface:
  - OpenAIEmbedder : real semantic embeddings (costs money, needs a key)
  - HashEmbedder   : deterministic bag-of-words hashing, offline, free

The hash backend is NOT semantic -- it only matches on literal shared words.
It exists so you can test the pipeline (chunking, indexing, retrieval, ranking)
without burning API credits. Swap to OpenAI for real answer quality.
"""

import hashlib
import numpy as np


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to unit length so inner product == cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    return vectors / norms


class HashEmbedder:
    """Offline stand-in. Buckets each word into a fixed-size vector."""

    name = "hash-offline"
    dim = 512

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for token in text.lower().split():
                token = token.strip(".,()[]{}:;\"'`-")
                if not token:
                    continue
                bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
                vectors[row, bucket] += 1.0
        return _l2_normalize(vectors)


class OpenAIEmbedder:
    """text-embedding-3-small: 1536 dims, ~$0.02 per million tokens."""

    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI

        self.client = OpenAI()  # reads OPENAI_API_KEY from the environment
        self.name = model
        self.model = model
        self.dim = 1536

    def embed(self, texts: list[str], batch_size: int = 100) -> np.ndarray:
        out: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            out.extend(item.embedding for item in response.data)
            print(f"  embedded {min(start + batch_size, len(texts))}/{len(texts)}")
        return _l2_normalize(np.array(out, dtype="float32"))


def get_embedder(backend: str):
    if backend == "openai":
        return OpenAIEmbedder()
    if backend == "hash":
        return HashEmbedder()
    raise ValueError(f"unknown embedding backend: {backend!r} (use 'openai' or 'hash')")
