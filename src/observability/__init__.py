"""
Observability module for LLM observability using Langfuse.

Provides:
- Trace management for RAG queries
- Generation logging (LLM calls)
- Retrieval and reranking spans
- User feedback collection
- Evaluation score logging
- Prompt management
"""

from .langfuse_client import (
    LangfuseClient,
    get_langfuse_client,
    init_langfuse,
    shutdown_langfuse,
    trace_rag_query,
    trace_document_ingestion,
    log_user_feedback,
    log_evaluation_score,
    trace_llm_call,
    trace_retrieval,
    trace_reranking,
)

__all__ = [
    "LangfuseClient",
    "get_langfuse_client",
    "init_langfuse",
    "shutdown_langfuse",
    "trace_rag_query",
    "trace_document_ingestion",
    "log_user_feedback",
    "log_evaluation_score",
    "trace_llm_call",
    "trace_retrieval",
    "trace_reranking",
]