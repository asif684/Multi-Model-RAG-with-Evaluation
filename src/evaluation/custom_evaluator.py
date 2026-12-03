"""
Custom RAG Evaluation Metrics
=============================

This module implements RAGAS-compatible evaluation metrics without external
dependencies. It provides faithful implementations of the core RAGAS metrics:

1. Faithfulness: Does the answer stay faithful to retrieved contexts?
2. Answer Relevancy: How relevant is the answer to the question?
3. Context Precision: Are retrieved contexts relevant at each rank?
4. Context Recall: Does retrieved context cover the ground truth?
5. Context Relevancy: How relevant are contexts to the question?

Implementation Details:
- Faithfulness: Uses cross-encoder (entailment) to check if answer claims
  are supported by contexts. Falls back to semantic similarity.
- Answer Relevancy: Cosine similarity between question and answer embeddings.
- Context Precision: Average precision of relevant contexts at each rank.
- Context Recall: Fraction of ground truth sentences covered by contexts.
- Context Relevancy: Average similarity between question and contexts.

Dependencies:
- sentence-transformers: CrossEncoder for faithfulness
- embeddings: Embedder for semantic similarity
- config: Configuration management

Usage:
    from evaluation import create_evaluator

    evaluator = create_evaluator()
    result = evaluator.evaluate_rag_pipeline(rag, questions, ground_truths)
    evaluator.print_summary(result)
"""

import os
import json
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path
from collections import Counter

from sentence_transformers import CrossEncoder
from embeddings import create_embedder
from retrieval.retriever import RetrievalResult

from config import config


@dataclass
class EvaluationSample:
    """
    Single evaluation sample.

    Attributes:
        question: The question asked
        ground_truth: Reference/correct answer
        answer: Generated answer from RAG system
        contexts: List of retrieved context strings
        metadata: Additional information
    """
    question: str
    ground_truth: str
    answer: str
    contexts: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """
    Complete evaluation results.

    Attributes:
        scores: Aggregated metric scores (metric_name → score)
        per_sample_scores: List of per-sample metric scores
        metadata: Evaluation metadata (sample count, metrics used, etc.)
    """
    scores: Dict[str, float]
    per_sample_scores: List[Dict[str, float]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class CustomRAGEvaluator:
    """
    Custom implementation of RAGAS metrics without external dependencies.

    This evaluator implements the core RAGAS metrics using only
    sentence-transformers and numpy, avoiding the full RAGAS library
    which has complex dependencies.

    Metrics Implemented:
    1. Faithfulness: Answer consistency with retrieved contexts
       - Uses cross-encoder entailment checking
       - Falls back to semantic similarity
    2. Answer Relevancy: Answer relevance to the question
       - Semantic similarity between question and answer
    3. Context Precision: Relevance of contexts at each rank
       - Average precision of relevant contexts
    4. Context Recall: Ground truth coverage by contexts
       - Fraction of GT sentences covered by contexts
    5. Context Relevancy: Question-context relevance
       - Average question-context similarity

    Example:
        evaluator = CustomRAGEvaluator()
        result = evaluator.evaluate_rag_pipeline(rag, questions, ground_truths)
        evaluator.print_summary(result)
    """

    def __init__(
        self,
        metrics: Optional[List[str]] = None,
        embedding_model: Optional[str] = None,
        reranker_model: Optional[str] = None,
    ):
        """
        Initialize evaluator.

        Args:
            metrics: List of metric names to compute (default: all 5)
            embedding_model: Embedding model for semantic similarity
            reranker_model: Cross-encoder for faithfulness checking
        """
        self.metrics_list = metrics or config.get("evaluation", "metrics", [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
            "context_relevancy",
        ])
        self.embedding_model_name = embedding_model or config.embedding_model
        self.reranker_model_name = reranker_model or config.get("reranker", "model", "cross-encoder/ms-marco-MiniLM-L-6-v2")

        # Initialize embedder for semantic similarity
        self.embedder = create_embedder(model_name=self.embedding_model_name)

        # Initialize cross-encoder for faithfulness (entailment)
        try:
            self.reranker = CrossEncoder(self.reranker_model_name)
        except Exception:
            self.reranker = None
            print("Warning: Could not load cross-encoder for faithfulness metric")

        print(f"Custom RAG evaluator initialized with metrics: {self.metrics_list}")

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))

    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get embeddings for a list of texts."""
        result = self.embedder.embed_texts(texts, show_progress=False)
        return result.embeddings

    def faithfulness(self, answer: str, contexts: List[str]) -> float:
        """
        Faithfulness: Does the answer stay faithful to the provided contexts?

        Uses cross-encoder to check if answer claims are entailed by contexts.
        Falls back to semantic similarity if cross-encoder unavailable.

        Args:
            answer: Generated answer text
            contexts: List of retrieved context strings

        Returns:
            Faithfulness score in [0, 1]
        """
        if not contexts or not answer.strip():
            return 0.0

        if self.reranker is None:
            # Fallback: semantic similarity between answer and combined contexts
            answer_emb = self._get_embeddings([answer])[0]
            context_emb = self._get_embeddings([" ".join(contexts)])[0]
            return max(0.0, self._cosine_similarity(answer_emb, context_emb))

        # Check each sentence in answer against contexts
        sentences = [s.strip() for s in answer.split('.') if s.strip()]
        if not sentences:
            return 0.0

        supported = 0
        for sent in sentences:
            # Check if sentence is entailed by any context
            pairs = [(ctx, sent) for ctx in contexts]
            scores = self.reranker.predict(pairs)
            if max(scores) > 0.5:  # Threshold for entailment
                supported += 1

        return supported / len(sentences)

    def answer_relevancy(self, question: str, answer: str) -> float:
        """
        Answer Relevancy: How relevant is the answer to the question?

        Uses semantic similarity between question and answer embeddings.

        Args:
            question: Question string
            answer: Generated answer

        Returns:
            Relevancy score in [0, 1]
        """
        if not question.strip() or not answer.strip():
            return 0.0

        q_emb = self._get_embeddings([question])[0]
        a_emb = self._get_embeddings([answer])[0]

        # Normalize cosine similarity to [0, 1] range
        sim = self._cosine_similarity(q_emb, a_emb)
        return max(0.0, min(1.0, (sim + 1) / 2))

    def context_precision(self, question: str, contexts: List[str], ground_truth: str) -> float:
        """
        Context Precision: Are the retrieved contexts relevant to the ground truth?

        Measures precision of relevant contexts at each rank (average precision).

        Args:
            question: Question string
            contexts: Retrieved context strings (in rank order)
            ground_truth: Reference answer

        Returns:
            Average precision score in [0, 1]
        """
        if not contexts or not ground_truth.strip():
            return 0.0

        gt_emb = self._get_embeddings([ground_truth])[0]

        precisions = []
        relevant_count = 0

        for i, ctx in enumerate(contexts):
            ctx_emb = self._get_embeddings([ctx])[0]
            sim = self._cosine_similarity(gt_emb, ctx_emb)

            # Consider relevant if similarity > threshold
            is_relevant = sim > 0.5
            if is_relevant:
                relevant_count += 1

            # Precision at this rank
            precisions.append(relevant_count / (i + 1))

        # Average precision
        return np.mean(precisions) if precisions else 0.0

    def context_recall(self, contexts: List[str], ground_truth: str) -> float:
        """
        Context Recall: Does the retrieved context cover the ground truth?

        Measures how much of the ground truth is covered by retrieved contexts.

        Args:
            contexts: Retrieved context strings
            ground_truth: Reference answer

        Returns:
            Recall score in [0, 1]
        """
        if not contexts or not ground_truth.strip():
            return 0.0

        gt_emb = self._get_embeddings([ground_truth])[0]

        # Check coverage of ground truth by contexts
        max_similarities = []
        gt_sentences = [s.strip() for s in ground_truth.split('.') if s.strip()]

        if not gt_sentences:
            return 0.0

        for gt_sent in gt_sentences:
            gt_sent_emb = self._get_embeddings([gt_sent])[0]
            max_sim = max(
                self._cosine_similarity(gt_sent_emb, self._get_embeddings([ctx])[0])
                for ctx in contexts
            )
            max_similarities.append(max_sim)

        # Recall = fraction of GT sentences covered
        covered = sum(1 for sim in max_similarities if sim > 0.5)
        return covered / len(gt_sentences)

    def context_relevancy(self, question: str, contexts: List[str]) -> float:
        """
        Context Relevancy: How relevant are the retrieved contexts to the question?

        Args:
            question: Question string
            contexts: Retrieved context strings

        Returns:
            Relevancy score in [0, 1]
        """
        if not contexts or not question.strip():
            return 0.0

        q_emb = self._get_embeddings([question])[0]

        similarities = []
        for ctx in contexts:
            ctx_emb = self._get_embeddings([ctx])[0]
            sim = self._cosine_similarity(q_emb, ctx_emb)
            similarities.append(sim)

        # Average similarity, normalized to [0, 1]
        avg_sim = np.mean(similarities)
        return max(0.0, min(1.0, (avg_sim + 1) / 2))

    def compute_metric(self, metric_name: str, sample: EvaluationSample) -> float:
        """Compute a single metric for a sample."""
        if metric_name == "faithfulness":
            return self.faithfulness(sample.answer, sample.contexts)
        elif metric_name == "answer_relevancy":
            return self.answer_relevancy(sample.question, sample.answer)
        elif metric_name == "context_precision":
            return self.context_precision(sample.question, sample.contexts, sample.ground_truth)
        elif metric_name == "context_recall":
            return self.context_recall(sample.contexts, sample.ground_truth)
        elif metric_name == "context_relevancy":
            return self.context_relevancy(sample.question, sample.contexts)
        else:
            return 0.0

    def evaluate_samples(self, samples: List[EvaluationSample]) -> EvaluationResult:
        """Evaluate multiple samples."""
        if not samples:
            raise ValueError("No samples provided")

        per_sample_scores = []

        for sample in samples:
            sample_scores = {}
            for metric in self.metrics_list:
                try:
                    score = self.compute_metric(metric, sample)
                    sample_scores[metric] = score
                except Exception as e:
                    print(f"Warning: Failed to compute {metric}: {e}")
                    sample_scores[metric] = 0.0
            per_sample_scores.append(sample_scores)

        # Aggregate scores
        aggregated = {}
        for metric in self.metrics_list:
            scores = [s.get(metric, 0.0) for s in per_sample_scores]
            aggregated[metric] = float(np.mean(scores)) if scores else 0.0

        return EvaluationResult(
            scores=aggregated,
            per_sample_scores=per_sample_scores,
            metadata={
                "num_samples": len(samples),
                "metrics_used": self.metrics_list,
                "embedding_model": self.embedding_model_name,
            }
        )

    def evaluate_rag_pipeline(
        self,
        rag_pipeline,
        test_questions: List[str],
        ground_truths: List[str],
    ) -> EvaluationResult:
        """
        Evaluate a RAG pipeline on test questions.

        Args:
            rag_pipeline: RAGPipeline instance
            test_questions: List of test questions
            ground_truths: List of ground truth answers

        Returns:
            EvaluationResult with aggregated scores
        """
        if len(test_questions) != len(ground_truths):
            raise ValueError("Number of questions must match number of ground truths")

        samples = []

        print(f"Running RAG pipeline on {len(test_questions)} test questions...")
        for i, (question, ground_truth) in enumerate(zip(test_questions, ground_truths)):
            print(f"  [{i+1}/{len(test_questions)}] {question[:60]}...")

            try:
                response = rag_pipeline.query(question, top_k=5)
                samples.append(EvaluationSample(
                    question=question,
                    ground_truth=ground_truth,
                    answer=response.answer,
                    contexts=[r.content for r in response.retrieved_context],
                    metadata={"question_idx": i},
                ))
            except Exception as e:
                print(f"    Warning: Query failed: {e}")
                samples.append(EvaluationSample(
                    question=question,
                    ground_truth=ground_truth,
                    answer=f"ERROR: {str(e)}",
                    contexts=[],
                    metadata={"question_idx": i, "error": str(e)},
                ))

        return self.evaluate_samples(samples)

    def load_test_set(self, file_path: str) -> List[EvaluationSample]:
        """Load test set from JSON file."""
        with open(file_path, 'r') as f:
            data = json.load(f)

        samples = []
        for item in data:
            samples.append(EvaluationSample(
                question=item["question"],
                ground_truth=item["ground_truth"],
                answer=item.get("answer", ""),
                contexts=item.get("contexts", []),
                metadata=item.get("metadata", {}),
            ))

        return samples

    def save_results(self, result: EvaluationResult, file_path: str):
        """Save evaluation results to JSON file."""
        output = {
            "scores": result.scores,
            "metadata": result.metadata,
            "per_sample_scores": result.per_sample_scores,
        }

        with open(file_path, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"Results saved to {file_path}")

    def print_summary(self, result: EvaluationResult):
        """Print evaluation summary."""
        print("\n" + "=" * 60)
        print("CUSTOM RAG EVALUATION RESULTS")
        print("=" * 60)
        print(f"Samples evaluated: {result.metadata.get('num_samples', 'N/A')}")
        print(f"Metrics: {', '.join(result.metadata.get('metrics_used', []))}")
        print("-" * 60)
        for metric, score in result.scores.items():
            print(f"  {metric:25s}: {score:.4f}")
        print("-" * 60)
        avg_score = sum(result.scores.values()) / len(result.scores) if result.scores else 0
        print(f"  {'AVERAGE':25s}: {avg_score:.4f}")
        print("=" * 60)


def create_evaluator(**kwargs) -> CustomRAGEvaluator:
    """
    Factory function to create CustomRAGEvaluator.

    Allows dependency injection and easier testing.

    Args:
        **kwargs: Arguments passed to CustomRAGEvaluator constructor

    Returns:
        CustomRAGEvaluator instance
    """
    return CustomRAGEvaluator(**kwargs)