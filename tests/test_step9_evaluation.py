"""Test script for Step 9: Custom RAG Evaluation."""

import sys
import os
import json
import tempfile
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_evaluator_creation():
    """Test custom evaluator creation."""
    print("Testing CustomRAGEvaluator creation...")
    try:
        from evaluation import create_evaluator

        evaluator = create_evaluator()

        print(f"  [OK] Evaluator created with metrics: {evaluator.metrics_list}")
        return True

    except Exception as e:
        print(f"  [FAIL] Evaluator creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_sample_preparation():
    """Test evaluation sample preparation."""
    print("\nTesting sample preparation...")
    try:
        from evaluation import CustomRAGEvaluator, EvaluationSample

        evaluator = CustomRAGEvaluator(metrics=["faithfulness", "answer_relevancy"])

        samples = [
            EvaluationSample(
                question="What is attention?",
                ground_truth="Attention is a mechanism that allows models to focus on relevant parts.",
                answer="Attention computes query-key compatibility for weighted value summation.",
                contexts=["Attention mechanism allows models to focus on relevant parts of input."],
            ),
            EvaluationSample(
                question="How does self-attention work?",
                ground_truth="Self-attention computes attention within the same sequence.",
                answer="Self-attention uses queries, keys, and values from the same sequence.",
                contexts=["Self-attention captures relationships between tokens in a sequence."],
            ),
        ]

        print(f"  [OK] Created {len(samples)} evaluation samples")
        for s in samples:
            print(f"       Q: {s.question[:50]}...")

        return True

    except Exception as e:
        print(f"  [FAIL] Sample preparation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_metric_computation():
    """Test individual metric computations."""
    print("\nTesting metric computations...")
    try:
        from evaluation import CustomRAGEvaluator, EvaluationSample

        evaluator = CustomRAGEvaluator(metrics=[
            "faithfulness", "answer_relevancy",
            "context_precision", "context_recall", "context_relevancy"
        ])

        # Test sample
        sample = EvaluationSample(
            question="What is the attention mechanism in transformers?",
            ground_truth="The attention mechanism computes weighted sums of values based on query-key dot product compatibility.",
            answer="Attention computes query-key dot products for weighted value summation.",
            contexts=[
                "The attention mechanism allows the model to focus on relevant parts of the input.",
                "Attention computes compatibility between queries and keys using dot product.",
            ],
        )

        print("  Testing individual metrics:")

        faith = evaluator.faithfulness(sample.answer, sample.contexts)
        print(f"    faithfulness: {faith:.4f}")

        relevancy = evaluator.answer_relevancy(sample.question, sample.answer)
        print(f"    answer_relevancy: {relevancy:.4f}")

        prec = evaluator.context_precision(sample.question, sample.contexts, sample.ground_truth)
        print(f"    context_precision: {prec:.4f}")

        recall = evaluator.context_recall(sample.contexts, sample.ground_truth)
        print(f"    context_recall: {recall:.4f}")

        ctx_rel = evaluator.context_relevancy(sample.question, sample.contexts)
        print(f"    context_relevancy: {ctx_rel:.4f}")

        return True

    except Exception as e:
        print(f"  [FAIL] Metric computation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_evaluation():
    """Test full evaluation on multiple samples."""
    print("\nTesting full evaluation...")
    try:
        from evaluation import CustomRAGEvaluator, EvaluationSample

        evaluator = CustomRAGEvaluator(metrics=[
            "faithfulness", "answer_relevancy",
            "context_precision", "context_recall", "context_relevancy"
        ])

        samples = [
            EvaluationSample(
                question="What is attention?",
                ground_truth="Attention is a mechanism for focusing on relevant parts.",
                answer="Attention computes query-key compatibility.",
                contexts=["Attention allows models to focus on relevant parts."],
            ),
            EvaluationSample(
                question="How does multi-head attention work?",
                ground_truth="Multi-head attention runs attention in parallel with different projections.",
                answer="Multi-head attention captures different relationship types.",
                contexts=["Multi-head attention allows capturing different relationships."],
            ),
            EvaluationSample(
                question="What is the complexity of self-attention?",
                ground_truth="Self-attention has O(n²) complexity with respect to sequence length.",
                answer="Self-attention is quadratic in sequence length.",
                contexts=["Self-attention has O(n²) complexity due to query-key matrix multiplication."],
            ),
        ]

        result = evaluator.evaluate_samples(samples)

        print(f"  [OK] Evaluation completed on {result.metadata['num_samples']} samples")
        print(f"  Scores:")
        for metric, score in result.scores.items():
            print(f"    {metric}: {score:.4f}")

        # Print summary
        evaluator.print_summary(result)

        return True

    except Exception as e:
        print(f"  [FAIL] Full evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_results_saving():
    """Test saving evaluation results."""
    print("\nTesting results saving...")
    try:
        from evaluation import CustomRAGEvaluator, EvaluationResult
        import tempfile

        evaluator = CustomRAGEvaluator()

        # Create mock result
        result = EvaluationResult(
            scores={
                "faithfulness": 0.85,
                "answer_relevancy": 0.90,
                "context_precision": 0.80,
                "context_recall": 0.75,
            },
            per_sample_scores=[],
            metadata={
                "num_samples": 10,
                "metrics_used": ["faithfulness", "answer_relevancy", "context_precision", "context_recall"],
            }
        )

        # Save to temp file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name

        evaluator.save_results(result, temp_path)

        # Verify saved
        with open(temp_path, 'r') as f:
            saved = json.load(f)

        print(f"  [OK] Results saved and loaded back")
        print(f"       Scores: {saved['scores']}")

        # Cleanup
        os.unlink(temp_path)

        return True

    except Exception as e:
        print(f"  [FAIL] Results saving failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_ground_truth_creation():
    """Test creating ground truth file for the Attention paper."""
    print("\nTesting ground truth creation for test paper...")
    try:
        # Create a ground truth file for our test paper
        ground_truths = [
            {
                "question": "What is the attention mechanism?",
                "ground_truth": "The attention mechanism computes a weighted sum of values where weights are determined by query-key compatibility using dot product attention.",
                "contexts": [],
                "metadata": {"topic": "attention_basics"}
            },
            {
                "question": "How does multi-head attention work?",
                "ground_truth": "Multi-head attention projects queries, keys, and values multiple times with different learned projections, applies attention in parallel, then concatenates and projects the results.",
                "contexts": [],
                "metadata": {"topic": "multi_head_attention"}
            },
            {
                "question": "What is the computational complexity of self-attention?",
                "ground_truth": "Self-attention has O(n²) complexity with respect to sequence length n due to the query-key matrix multiplication.",
                "contexts": [],
                "metadata": {"topic": "complexity"}
            },
            {
                "question": "What are the components of the Transformer encoder layer?",
                "ground_truth": "Each encoder layer has a multi-head self-attention sub-layer and a position-wise feed-forward network, with residual connections and layer normalization around each.",
                "contexts": [],
                "metadata": {"topic": "encoder_architecture"}
            },
            {
                "question": "How does the Transformer decoder differ from the encoder?",
                "ground_truth": "The decoder has an additional cross-attention sub-layer that attends to the encoder output, and uses masked self-attention to prevent attending to future positions.",
                "contexts": [],
                "metadata": {"topic": "decoder_architecture"}
            },
        ]

        # Save to data/eval/
        eval_dir = Path(__file__).parent.parent / "data" / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)

        gt_path = eval_dir / "ground_truth.json"
        with open(gt_path, 'w') as f:
            json.dump(ground_truths, f, indent=2)

        print(f"  [OK] Created ground truth file with {len(ground_truths)} samples")
        print(f"       Saved to: {gt_path}")

        return True

    except Exception as e:
        print(f"  [FAIL] Ground truth creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all evaluation tests."""
    print("=" * 60)
    print("Step 9: Custom RAG Evaluation Verification")
    print("=" * 60)

    results = []
    results.append(("Evaluator Creation", test_evaluator_creation()))
    results.append(("Sample Preparation", test_sample_preparation()))
    results.append(("Metric Computation", test_metric_computation()))
    results.append(("Full Evaluation", test_full_evaluation()))
    results.append(("Results Saving", test_results_saving()))
    results.append(("Ground Truth Creation", test_ground_truth_creation()))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False

    if all_passed:
        print("\n[PASS] Step 9 verification PASSED - Ready for Step 10!")
        return 0
    else:
        print("\n[FAIL] Step 9 verification FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())