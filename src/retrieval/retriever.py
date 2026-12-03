"""
Multi-Modal Retrieval Module
============================

This module implements multi-modal retrieval with Reciprocal Rank Fusion (RRF).
It searches across text, table, and image collections simultaneously and
combines results using RRF for improved relevance.

Key Features:
- Multi-collection search (text, table, image)
- Reciprocal Rank Fusion (RRF) for result combination
- Per-modality filtering
- Configurable top-k and score thresholds
- Detailed score breakdown for analysis

RRF Algorithm:
    RRF score = Σ(1 / (k + rank_i)) for each modality
    where k=60 (configurable), rank_i is 1-indexed position in modality results

    Benefits of RRF:
    - No score normalization needed
    - Robust to different score distributions across modalities
    - Simple, parameter-free (except k)

Architecture:
1. Embed query using same embedder as documents
2. Search each modality collection in parallel
3. Apply RRF fusion to combine ranked lists
4. Return top-k fused results

Dependencies:
- vector_store: QdrantVectorStore for search
- embeddings: Embedder for query encoding
- config: Configuration management

Usage:
    from retrieval import create_retriever

    retriever = create_retriever()
    results = retriever.retrieve("What is attention mechanism?")

    # With filtering
    results = retriever.retrieve("attention", modalities=["text", "table"],
                                 filters={"text": {"page": 1}})
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np

from vector_store import QdrantVectorStore, SearchResult, create_vector_store
from embeddings import create_embedder
from config import config


@dataclass
class RetrievalResult:
    """
    Unified retrieval result combining data from all modalities.

    Attributes:
        id: Unique document/chunk identifier
        score: Fused RRF score (higher = more relevant)
        content: Text content of the chunk
        metadata: Full payload from vector store (page, source, etc.)
        modality: Source modality - "text", "table", or "image"
        source: Original source modality (same as modality)
    """
    id: str
    score: float
    content: str
    metadata: Dict[str, Any]
    modality: str  # text, table, image
    source: str = ""


class MultiModalRetriever:
    """
    Multi-modal retriever with Reciprocal Rank Fusion.

    This class coordinates retrieval across three modality-specific
    collections (text, table, image) and fuses results using
    Reciprocal Rank Fusion (RRF).

    RRF combines ranked lists from different modalities without
    requiring score normalization. The formula:

        RRF(d) = Σ(1 / (k + rank_modality(d)))

    where k=60 (default) and rank is 1-indexed position in modality results.

    RRF advantages:
    - No score calibration needed across modalities
    - Naturally handles missing modalities
    - Simple single parameter (k)
    - Proven effectiveness in IR literature

    Configuration (from config.yaml):
    - top_k: Default results to return (default: 10)
    - rrf_k: RRF constant (default: 60)
    - score_threshold: Minimum similarity (default: 0.3)

    Example:
        retriever = MultiModalRetriever()
        results = retriever.retrieve("attention mechanism")

        # With filters
        results = retriever.retrieve("attention",
            modalities=["text", "table"],
            filters={"text": {"page": 1}})
    """

    def __init__(
        self,
        vector_store: Optional[QdrantVectorStore] = None,
        embedder=None,
        top_k: Optional[int] = None,
        rrf_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ):
        """
        Initialize multi-modal retriever.

        Args:
            vector_store: QdrantVectorStore instance (None = create default)
            embedder: Embedder instance for query encoding (None = create default)
            top_k: Number of final results to return (default from config: 10)
            rrf_k: RRF constant parameter (default from config: 60)
            score_threshold: Minimum similarity score (default from config: 0.3)
        """
        self.vector_store = vector_store or create_vector_store()
        self.embedder = embedder or create_embedder()
        self.top_k = top_k or config.get("retrieval", "top_k", 10)
        self.rrf_k = rrf_k or config.get("retrieval", "rrf_k", 60)
        self.score_threshold = score_threshold or config.get("retrieval", "score_threshold", 0.3)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        modalities: Optional[List[str]] = None,
        filters: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant documents for a query using multi-modal RRF.

        This is the main retrieval method. It:
        1. Embeds the query using the same embedder as documents
        2. Searches each requested modality collection
        3. Applies Reciprocal Rank Fusion to combine results
        4. Returns top-k fused results

        Args:
            query: Natural language query string
            top_k: Number of final results (default from config)
            modalities: List of modalities to search ["text", "table", "image"]
            filters: Optional metadata filters per modality

        Returns:
            List of RetrievalResult sorted by fused RRF score (highest first)
        """
        top_k = top_k or self.top_k
        modalities = modalities or ["text", "table", "image"]
        filters = filters or {}

        # Step 1: Generate query embedding using same embedder as documents
        query_result = self.embedder.embed_texts([query])
        query_vector = query_result.embeddings[0].tolist()

        # Step 2: Search each modality collection independently
        all_results = {}
        for modality in modalities:
            if modality not in ["text", "table", "image"]:
                continue

            modality_filter = filters.get(modality)
            results = self.vector_store.search(
                collection_type=modality,
                query_vector=query_vector,
                limit=top_k * 2,  # Get extra for fusion
                score_threshold=self.score_threshold,
                filter_conditions=modality_filter,
            )
            all_results[modality] = results

        # Step 3: Apply RRF fusion
        fused_results = self._rrf_fusion(all_results, top_k)

        return fused_results

    def _rrf_fusion(
        self,
        modality_results: Dict[str, List[SearchResult]],
        top_k: int,
    ) -> List[RetrievalResult]:
        """
        Apply Reciprocal Rank Fusion to combine results from multiple modalities.

        RRF Formula: score = Σ(1 / (k + rank_i)) for each modality
        where k = rrf_k (default 60), rank_i is 1-indexed position in modality results.

        This method:
        1. Collects all unique documents with their ranks per modality
        2. Computes RRF score for each document
        3. Sorts by fused score descending
        4. Returns top-k results

        Args:
            modality_results: Dict mapping modality to SearchResult lists
            top_k: Number of final results to return

        Returns:
            List of RetrievalResult sorted by fused RRF score
        """
        # Track ranks per document per modality
        doc_scores = {}  # doc_id -> {modality: rank}
        doc_data = {}    # doc_id -> RetrievalResult

        # Collect ranks from each modality
        for modality, results in modality_results.items():
            for rank, result in enumerate(results):
                doc_id = result.id

                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {}
                    doc_data[doc_id] = RetrievalResult(
                        id=result.id,
                        score=0.0,
                        content=result.payload.get("content", ""),
                        metadata=result.payload,
                        modality=modality,
                        source=modality,
                    )

                # Store 1-indexed rank for this modality
                doc_scores[doc_id][modality] = rank + 1

        # Compute RRF scores
        for doc_id, ranks in doc_scores.items():
            rrf_score = 0.0
            for modality, rank in ranks.items():
                rrf_score += 1.0 / (self.rrf_k + rank)

            doc_data[doc_id].score = rrf_score

        # Sort by RRF score descending
        sorted_results = sorted(
            doc_data.values(),
            key=lambda x: x.score,
            reverse=True
        )

        return sorted_results[:top_k]

    def retrieve_with_scores(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Tuple[RetrievalResult, Dict[str, float]]]:
        """
        Retrieve with detailed per-modality scores.

        This variant returns both the fused result and the individual
        modality scores for analysis/debugging.

        Args:
            query: Query string
            top_k: Number of results to return

        Returns:
            List of (RetrievalResult, {modality: original_score}) tuples
        """
        top_k = top_k or self.top_k

        query_result = self.embedder.embed_texts([query])
        query_vector = query_result.embeddings[0].tolist()

        # Search all modalities
        all_results = {}
        for modality in ["text", "table", "image"]:
            results = self.vector_store.search(
                collection_type=modality,
                query_vector=query_vector,
                limit=top_k * 2,
                score_threshold=self.score_threshold,
            )
            all_results[modality] = results

        # Build detailed results with per-modality scores
        doc_data = {}
        doc_modality_scores = {}

        for modality, results in all_results.items():
            for rank, result in enumerate(results):
                doc_id = result.id

                if doc_id not in doc_data:
                    doc_data[doc_id] = RetrievalResult(
                        id=result.id,
                        score=0.0,
                        content=result.payload.get("content", ""),
                        metadata=result.payload,
                        modality=modality,
                        source=modality,
                    )
                    doc_modality_scores[doc_id] = {}

                # Store original similarity score
                doc_modality_scores[doc_id][modality] = result.score

                # Compute RRF score
                rrf_score = 1.0 / (self.rrf_k + rank + 1)
                doc_data[doc_id].score += rrf_score

        # Sort by RRF score
        sorted_ids = sorted(
            doc_data.keys(),
            key=lambda x: doc_data[x].score,
            reverse=True
        )

        results = [
            (doc_data[doc_id], doc_modality_scores[doc_id])
            for doc_id in sorted_ids[:top_k]
        ]

        return results


def create_retriever(**kwargs) -> MultiModalRetriever:
    """
    Factory function to create MultiModalRetriever.

    Allows dependency injection and easier testing.

    Args:
        **kwargs: Arguments passed to MultiModalRetriever constructor

    Returns:
        MultiModalRetriever instance
    """
    return MultiModalRetriever(**kwargs)