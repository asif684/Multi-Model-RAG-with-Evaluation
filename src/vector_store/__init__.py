"""
Vector Store module for Qdrant integration.

Provides high-level interface to Qdrant vector database for multi-modal RAG.

Components:
- QdrantVectorStore: Main client wrapper
- SearchResult: Search result container
- create_vector_store: Factory function

Usage:
    from vector_store import create_vector_store

    store = create_vector_store(path="./qdrant_data")
    store.upsert("text", embeddings, payloads)
    results = store.search("text", query_vector, limit=5)
"""

from .qdrant_client import QdrantVectorStore, SearchResult, create_vector_store

__all__ = [
    "QdrantVectorStore",
    "SearchResult",
    "create_vector_store",
]