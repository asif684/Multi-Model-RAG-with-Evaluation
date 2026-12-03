"""
Embeddings module for vector generation.

Provides embedding generation using sentence-transformers for semantic search.

Components:
- Embedder: SentenceTransformer wrapper with batching, normalization
- EmbeddingResult: Container for embeddings and metadata

Usage:
    from embeddings import create_embedder

    embedder = create_embedder()
    result = embedder.embed_texts(["text1", "text2"])
"""

from .embedder import Embedder, EmbeddingResult, create_embedder

__all__ = [
    "Embedder",
    "EmbeddingResult",
    "create_embedder",
]