"""
Evaluation module for RAG quality assessment.

Provides custom RAGAS-compatible evaluation metrics.

Components:
- CustomRAGEvaluator: Main evaluator class
- EvaluationSample: Single evaluation sample
- EvaluationResult: Aggregated results

Usage:
    from evaluation import create_evaluator

    evaluator = create_evaluator()
    result = evaluator.evaluate_rag_pipeline(rag, questions, ground_truths)
"""

from .custom_evaluator import CustomRAGEvaluator, EvaluationSample, EvaluationResult, create_evaluator

__all__ = [
    "CustomRAGEvaluator",
    "EvaluationSample",
    "EvaluationResult",
    "create_evaluator",
]