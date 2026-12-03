"""
Pipeline module for end-to-end RAG operations.

Provides complete RAG pipeline integrating all components:
document ingestion, embedding generation, vector storage, multi-modal retrieval,
cross-encoder reranking, and answer generation.

Components:
- RAGPipeline: Complete pipeline (ingestion + retrieval + generation)
- RAGResponse: Complete response container
- QueryEngine: Advanced query engine with decomposition

Usage:
    from pipeline import create_rag_pipeline

    rag = create_rag_pipeline()
    rag.ingest_document("document.pdf")
    response = rag.query("What is attention?")
"""

from .rag_pipeline import RAGPipeline, RAGResponse, create_rag_pipeline
from .query_engine import QueryEngine, QueryPlan, create_query_engine

__all__ = [
    "RAGPipeline",
    "RAGResponse",
    "create_rag_pipeline",
    "QueryEngine",
    "QueryPlan",
    "create_query_engine",
]