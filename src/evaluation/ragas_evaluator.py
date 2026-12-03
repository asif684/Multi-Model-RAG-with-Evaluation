"""RAGAS evaluation for RAG system quality assessment."""

import os
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    context_relevancy,
)
from datasets import Dataset

from retrieval.retriever import RetrievalResult
from generation.generator import GenerationResult
from config import config


@dataclass
class EvaluationSample:
    """Single evaluation sample."""
    question: str
    ground_truth: str
    answer: str
    contexts: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """Complete evaluation results."""
    scores: Dict[str, float]
    per_sample_scores: List[Dict[str, float]]
    metadata: Dict[str, Any] = field(default_factory=dict)


class RAGASEvaluator:
    """Evaluates RAG system using RAGAS metrics."""

    def __init__(
        self,
        metrics: Optional[List[str]] = None,
        llm_model: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ):
        """
        Initialize RAGAS evaluator.

        Args:
            metrics: List of metric names to compute
            llm_model: LLM model for evaluation (uses Groq)
            embedding_model: Embedding model for evaluation
        """
        self.metrics_list = metrics or config.get("evaluation", "metrics", [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
            "context_relevancy",
        ])
        self.llm_model = llm_model or config.get("evaluation", "llm_model", "llama-3.1-70b-versatile")
        self.embedding_model = embedding_model or config.get("evaluation", "embedding_model", "BAAI/bge-small-en-v1.5")

        # Map metric names to RAGAS metric objects
        self.metric_map = {
            "faithfulness": faithfulness,
            "answer_relevancy": answer_relevancy,
            "context_precision": context_precision,
            "context_recall": context_recall,
            "context_relevancy": context_relevancy,
        }

        self.selected_metrics = [
            self.metric_map[m] for m in self.metrics_list if m in self.metric_map
        ]

        print(f"RAGAS evaluator initialized with metrics: {[m.name for m in self.selected_metrics]}")

    def prepare_dataset(self, samples: List[EvaluationSample]) -> Dataset:
        """Convert evaluation samples to RAGAS dataset format."""
        data = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": [],
        }

        for sample in samples:
            data["question"].append(sample.question)
            data["answer"].append(sample.answer)
            data["contexts"].append(sample.contexts)
            data["ground_truth"].append(sample.ground_truth)

        return Dataset.from_dict(data)

    def evaluate_samples(self, samples: List[EvaluationSample]) -> EvaluationResult:
        """
        Evaluate a list of samples using RAGAS.

        Args:
            samples: List of EvaluationSample objects

        Returns:
            EvaluationResult with aggregated and per-sample scores
        """
        if not samples:
            raise ValueError("No samples provided for evaluation")

        # Prepare dataset
        dataset = self.prepare_dataset(samples)

        # Run evaluation
        print(f"Evaluating {len(samples)} samples with {len(self.selected_metrics)} metrics...")
        result = evaluate(
            dataset,
            metrics=self.selected_metrics,
        )

        # Extract scores
        scores = {k: float(v) for k, v in result.items()}

        # Per-sample scores (approximate from result)
        per_sample = []
        # Note: RAGAS doesn't directly return per-sample scores in this version
        # We'll compute them if needed

        return EvaluationResult(
            scores=scores,
            per_sample_scores=per_sample,
            metadata={
                "num_samples": len(samples),
                "metrics_used": [m.name for m in self.selected_metrics],
                "llm_model": self.llm_model,
                "embedding_model": self.embedding_model,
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
            EvaluationResult
        """
        if len(test_questions) != len(ground_truths):
            raise ValueError("Number of questions must match number of ground truths")

        samples = []

        print(f"Running RAG pipeline on {len(test_questions)} test questions...")
        for i, (question, ground_truth) in enumerate(zip(test_questions, ground_truths)):
            print(f"  [{i+1}/{len(test_questions)}] {question[:60]}...")

            # Get RAG response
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
                answer=item.get("answer", ""),  # Will be filled during evaluation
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
        print("RAGAS EVALUATION RESULTS")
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


def create_evaluator(**kwargs) -> RAGASEvaluator:
    """Factory function to create RAGASEvaluator."""
    return RAGASEvaluator(**kwargs)