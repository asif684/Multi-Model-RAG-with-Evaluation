"""
Cross-Encoder Reranker Module
=============================

This module implements cross-encoder reranking to improve retrieval relevance.
It uses a cross-encoder model to score (query, document) pairs, providing
more accurate relevance scoring than bi-encoder similarity alone.

Key Features:
- Cross-encoder scoring for (query, document) pairs
- Score fusion: combines original RRF score with cross-encoder score
- Configurable fusion weight (alpha)
- Batch processing for efficiency
- Pipeline integration with retriever

Architecture:
1. Retriever gets initial results via RRF (bi-encoder)
2. Reranker scores (query, doc) pairs with cross-encoder
4. Fuses scores: alpha * cross_encoder + (1-alpha) * RRF
5. Returns top-k reranked results

Cross-Encoder vs Bi-Encoder:
- Bi-encoder (retriever): Embeds query and doc separately, fast but less accurate
- Cross-encoder (reranker): Processes query+doc together, slower but more accurate

Dependencies:
- sentence-transformers: CrossEncoder model
- config: Configuration management

Usage:
    from retrieval import CrossEncoderReranker, RetrievalPipeline

    # Standalone reranker
    reranker = CrossEncoderReranker()
    reranked = reranker.rerank(query, results)

    # Full pipeline with reranking
    pipeline = RetrievalPipeline(use_reranker=True)
    results = pipeline.retrieve("What is attention?")
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np

from sentence_transformers import CrossEncoder
from retrieval.retriever import RetrievalResult, MultiModalRetriever
from config import config


@dataclass
class RerankedResult:
    """
    Result after cross-encoder reranking.

    Attributes:
        result: Original RetrievalResult
        rerank_score: Fused score (cross-encoder + RRF weighted)
        original_score: Original RRF score from retriever
    """
    result: RetrievalResult
    rerank_score: float
    original_score: float


class CrossEncoderReranker:
    """
    Reranks retrieval results using a cross-encoder model.

    Cross-encoders process (query, document) pairs jointly, providing
    more accurate relevance scoring than bi-encoder similarity alone.
    This is applied as a second stage after initial bi-encoder retrieval.

    Model:
    - Default: cross-encoder/ms-marco-MiniLM-L-6-v2
    - Trained on MS MARCO passage ranking dataset
    - 6-layer MiniLM, ~22M parameters
    - Input: (query, passage) pair
    - Output: Relevance score (higher = more relevant)

    Usage:
        reranker = CrossEncoderReranker()
        reranked = reranker.rerank(query, initial_results)

        # With score fusion
        reranked = reranker.rerank_with_fusion(query, results, alpha=0.7)
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 16,
        top_k: Optional[int] = None,
    ):
        """
        Initialize cross-encoder reranker.

        Args:
            model_name: Cross-encoder model name (default from config)
            device: Device to run on - "cpu", "cuda", "mps" (default from config)
            batch_size: Batch size for inference (default from config: 16)
            top_k: Number of results to rerank (default from config: 5)
        """
        self.model_name = model_name or config.get("reranker", "model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.device = device or config.get("reranker", "device", "cpu")
        self.batch_size = batch_size or config.get("reranker", "batch_size", 16)
        self.top_k = top_k or config.get("retrieval", "rerank_top_k", 5)

        print(f"Loading reranker model: {self.model_name} on {self.device}")
        self.model = CrossEncoder(
            self.model_name,
            device=self.device,
        )
        print("Reranker model loaded")

    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> List[RerankedResult]:
        """
        Rerank results using cross-encoder scores only.

        Args:
            query: Original query string
            results: List of RetrievalResult from initial retrieval
            top_k: Number of top results to return

        Returns:
            List of RerankedResult sorted by cross-encoder score
        """
        if not results:
            return []

        top_k = top_k or self.top_k
        top_k = min(top_k, len(results))

        # Prepare (query, content) pairs for cross-encoder
        pairs = [(query, r.content) for r in results]

        # Get cross-encoder relevance scores
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        # Create reranked results
        reranked = []
        for result, score in zip(results, scores):
            reranked.append(RerankedResult(
                result=result,
                rerank_score=float(score),
                original_score=result.score,
            ))

        # Sort by cross-encoder score descending
        reranked.sort(key=lambda x: x.rerank_score, reverse=True)

        return reranked[:top_k]

    def rerank_with_fusion(
        self,
        query: str,
        results: List[RetrievalResult],
        alpha: float = 0.7,
        top_k: Optional[int] = None,
    ) -> List[RerankedResult]:
        """
        Rerank with score fusion (original RRF + cross-encoder).

        Combines original RRF score with cross-encoder score:
            fused = alpha * cross_encoder_norm + (1-alpha) * RRF_norm

        Both scores are min-max normalized to [0, 1] before fusion.

        Args:
            query: Original query string
            results: List of RetrievalResult to rerank
            alpha: Weight for cross-encoder score (default: 0.7)
            top_k: Number of top results to return

        Returns:
            List of RerankedResult sorted by fused score
        """
        if not results:
            return []

        top_k = top_k or self.top_k
        top_k = min(top_k, len(results))

        # Prepare pairs for cross-encoder
        pairs = [(query, r.content) for r in results]
        ce_scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)

        # Normalize scores to [0, 1] range
        ce_scores = np.array(ce_scores)
        original_scores = np.array([r.score for r in results])

        # Min-max normalization for cross-encoder scores
        if ce_scores.max() > ce_scores.min():
            ce_norm = (ce_scores - ce_scores.min()) / (ce_scores.max() - ce_scores.min())
        else:
            ce_norm = np.ones_like(ce_scores) * 0.5

        # Min-max normalization for original RRF scores
        if original_scores.max() > original_scores.min():
            orig_norm = (original_scores - original_scores.min()) / (original_scores.max() - original_scores.min())
        else:
            orig_norm = np.ones_like(original_scores) * 0.5

        # Fused score: weighted combination
        fused_scores = alpha * ce_norm + (1 - alpha) * orig_norm

        reranked = []
        for result, ce_score, orig_score, fused in zip(results, ce_scores, original_scores, fused_scores):
            reranked.append(RerankedResult(
                result=result,
                rerank_score=float(fused),
                original_score=orig_score,
            ))

        reranked.sort(key=lambda x: x.rerank_score, reverse=True)

        return reranked[:top_k]


class RetrievalPipeline:
    """
    Complete retrieval pipeline with optional reranking.

    This class combines the MultiModalRetriever with optional
    CrossEncoderReranker for a complete two-stage retrieval system:

    Stage 1: Multi-modal retrieval with RRF (bi-encoder)
    Stage 2: Cross-encoder reranking (optional)

    Configuration:
    - use_reranker: Enable/disable reranking (default: True)
    - rerank_alpha: Fusion weight for cross-encoder (default: 0.7)

    Example:
        pipeline = RetrievalPipeline(use_reranker=True, rerank_alpha=0.7)
        results = pipeline.retrieve("What is attention?", top_k=5)
    """

    def __init__(
        self,
        retriever: Optional[MultiModalRetriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        use_reranker: bool = True,
        rerank_alpha: float = 0.7,
    ):
        """
        Initialize retrieval pipeline.

        Args:
            retriever: MultiModalRetriever instance (None = create default)
            reranker: CrossEncoderReranker instance (None = create default)
            use_reranker: Whether to apply reranking (default: True)
            rerank_alpha: Weight for cross-encoder in fusion (default: 0.7)
        """
        self.retriever = retriever or MultiModalRetriever()
        self.reranker = reranker
        self.use_reranker = use_reranker
        self.rerank_alpha = rerank_alpha

        # Initialize reranker if needed
        if self.use_reranker and self.reranker is None:
            try:
                self.reranker = CrossEncoderReranker()
            except Exception as e:
                print(f"Warning: Could not initialize reranker: {e}")
                self.use_reranker = False

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        modalities: Optional[List[str]] = None,
        filters: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[RetrievalResult]:
        """
        Full retrieval with optional reranking.

        Pipeline:
        1. Multi-modal retrieval with RRF (get extra for reranking)
        2. Cross-encoder reranking with score fusion (if enabled)
        3. Return top-k final results

        Args:
            query: Query string
            top_k: Number of final results
            modalities: Modalities to search
            filters: Optional filters per modality

        Returns:
            List of RetrievalResult sorted by relevance
        """
        # Initial retrieval (get more for reranking)
        initial_k = (top_k or 5) * 3 if self.use_reranker else (top_k or 5)

        results = self.retriever.retrieve(
            query=query,
            top_k=initial_k,
            modalities=modalities,
            filters=filters,
        )

        if not self.use_reranker or not self.reranker:
            return results[: (top_k or 5)]

        # Rerank with score fusion
        reranked = self.reranker.rerank_with_fusion(
            query=query,
            results=results,
            alpha=self.rerank_alpha,
            top_k=top_k or 5,
        )

        # Return just the results (not RerankedResult wrapper)
        return [r.result for r in reranked]


def create_retrieval_pipeline(**kwargs) -> RetrievalPipeline:
    """
    Factory function to create RetrievalPipeline.

    Allows dependency injection and easier testing.

    Args:
        **kwargs: Arguments passed to RetrievalPipeline constructor

    Returns:
        RetrievalPipeline instance
    """
    return RetrievalPipeline(**kwargs)