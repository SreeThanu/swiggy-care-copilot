"""Sentence embeddings with all-MiniLM-L6-v2, shared by Parts C, D and E.

The model is downloaded automatically from the public Hugging Face hub the
first time it is needed (no key or account), then loaded from the local
cache. It always runs on the CPU so results are the same on every machine.
"""
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_DIM, EMBEDDING_MODEL_NAME


@lru_cache(maxsize=1)
def load_embedder():
    """The sentence-embedding model, loaded once per process on the CPU."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")


def embed_texts(texts, batch_size=64):
    """Embed a list of strings; returns a float32 array with 384 columns."""
    vectors = load_embedder().encode(list(texts), batch_size=batch_size,
                                     convert_to_numpy=True, show_progress_bar=False)
    vectors = np.asarray(vectors, dtype=np.float32)
    assert vectors.shape[1] == EMBEDDING_DIM, f"expected {EMBEDDING_DIM} columns, got {vectors.shape[1]}"
    return vectors
