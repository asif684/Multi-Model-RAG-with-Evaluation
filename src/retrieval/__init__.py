"""
Retrieval module for multi-modal search and reranking.

Provides multi-modal retrieval with Reciprocal Rank Fusion (RRF)
and optional cross-encoder reranking.

Components:
- MultiModalRetriever: RRF-based multi-collection retrieval
- RetrievalResult: Unified retrieval result
- CrossEncoderReranker: Cross-encoder reranking
- RetrievalPipeline: Complete pipeline with optional reranking

Usage:
    from retrieval import create_retriever, create_retrieval_pipeline

    retriever = create_retriever()
    results = retriever.retrieve("query")

    pipeline = create_retrieval_pipeline()
    results = pipeline.retrieve("query")
"""

from .retriever import MultiModalRetriever, RetrievalResult, create_retriever
from .reranker import CrossEncoderReranker, RerankedResult, RetrievalPipeline, create_retrieval_pipeline

__all__ = [
    "MultiModalRetriever",
    "RetrievalResult",
    "create_retriever",
    "CrossEncoderReranker",
    "RerankedResult",
    "RetrievalPipeline",
    "create_retrieval_pipeline",
]