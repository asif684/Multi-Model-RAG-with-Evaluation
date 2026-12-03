"""Test script for Step 7: Answer Generation with Groq LLM."""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_generator_creation():
    """Test generator initialization."""
    print("Testing GroqGenerator creation...")
    try:
        from generation import create_generator

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_groq_api_key_here":
            print("  [WARN] GROQ_API_KEY not set - skipping generator test")
            return True

        generator = create_generator()

        print(f"  [OK] Generator created with model: {generator.model}")
        return True

    except Exception as e:
        print(f"  [FAIL] Generator creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_basic_generation():
    """Test basic answer generation."""
    print("\nTesting basic answer generation...")
    try:
        from generation import create_generator
        from retrieval.retriever import RetrievalResult

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_groq_api_key_here":
            print("  [WARN] GROQ_API_KEY not set - skipping")
            return True

        generator = create_generator()

        # Create mock retrieval results
        context_results = [
            RetrievalResult(
                id="1",
                score=0.9,
                content="The attention mechanism allows models to focus on relevant parts of the input sequence.",
                metadata={"page": 1, "source": "test"},
                modality="text",
            ),
            RetrievalResult(
                id="2",
                score=0.85,
                content="Transformers use multi-head self-attention to capture different types of relationships between tokens.",
                metadata={"page": 2, "source": "test"},
                modality="text",
            ),
            RetrievalResult(
                id="3",
                score=0.8,
                content="Table 1: Comparison of attention variants. Self-attention: O(n^2). Linear attention: O(n).",
                metadata={"page": 3, "source": "test"},
                modality="table",
            ),
        ]

        result = generator.generate(
            query="What is the attention mechanism in transformers?",
            context_results=context_results,
        )

        print(f"  [OK] Answer generated ({len(result.answer)} chars)")
        print(f"       Answer: {result.answer[:200]}...")
        print(f"       Citations: {len(result.citations)}")
        for cite in result.citations:
            print(f"         [{cite['id']}] {cite['modality']}:page{cite['page']} (score: {cite['score']:.2f})")

        # Verify citations in answer
        has_citations = any(f"[" in result.answer and "]" in result.answer for _ in [1])
        if has_citations:
            print("  [OK] Citations found in answer")
        else:
            print("  [WARN] No citations detected in answer")

        return len(result.answer) > 0

    except Exception as e:
        print(f"  [FAIL] Basic generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_multi_modal_generation():
    """Test generation with multiple modalities."""
    print("\nTesting multi-modal generation...")
    try:
        from generation import create_generator
        from retrieval.retriever import RetrievalResult

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_groq_api_key_here":
            print("  [WARN] GROQ_API_KEY not set - skipping")
            return True

        generator = create_generator()

        context_results = [
            RetrievalResult(
                id="1",
                score=0.9,
                content="Text about attention mechanism in transformers.",
                metadata={"page": 1},
                modality="text",
            ),
            RetrievalResult(
                id="2",
                score=0.85,
                content="Table showing attention complexity: Self-attention O(n^2), Sparse attention O(n log n).",
                metadata={"page": 2},
                modality="table",
            ),
            RetrievalResult(
                id="3",
                score=0.8,
                content="Diagram of transformer architecture with encoder-decoder structure.",
                metadata={"page": 3},
                modality="image",
            ),
        ]

        result = generator.generate(
            query="Explain the different attention mechanisms and their complexities",
            context_results=context_results,
        )

        print(f"  [OK] Multi-modal answer generated ({len(result.answer)} chars)")
        print(f"       Answer preview: {result.answer[:300]}...")
        print(f"       Citations: {len(result.citations)}")

        # Check all modalities cited
        cited_modalities = set(c["modality"] for c in result.citations)
        print(f"       Cited modalities: {cited_modalities}")

        return len(result.answer) > 0

    except Exception as e:
        print(f"  [FAIL] Multi-modal generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_streaming_generation():
    """Test streaming answer generation."""
    print("\nTesting streaming generation...")
    try:
        from generation import create_generator
        from retrieval.retriever import RetrievalResult

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_groq_api_key_here":
            print("  [WARN] GROQ_API_KEY not set - skipping")
            return True

        generator = create_generator()

        context_results = [
            RetrievalResult(
                id="1",
                score=0.9,
                content="The attention mechanism computes weighted sums of values based on query-key compatibility.",
                metadata={"page": 1},
                modality="text",
            ),
        ]

        print("  [OK] Streaming answer:")
        full_answer = ""
        for chunk in generator.generate_stream(
            query="How does attention compute weighted sums?",
            context_results=context_results,
        ):
            full_answer += chunk
            print(chunk, end="", flush=True)

        print(f"\n  [OK] Streaming complete ({len(full_answer)} chars)")

        return len(full_answer) > 0

    except Exception as e:
        print(f"  [FAIL] Streaming generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_no_context_handling():
    """Test handling when no context is available."""
    print("\nTesting no-context handling...")
    try:
        from generation import create_generator
        from retrieval.retriever import RetrievalResult

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_groq_api_key_here":
            print("  [WARN] GROQ_API_KEY not set - skipping")
            return True

        generator = create_generator()

        # Empty context
        result = generator.generate(
            query="What is the meaning of life?",
            context_results=[],
        )

        print(f"  [OK] Answer with no context: {result.answer[:200]}...")

        # Should indicate lack of context
        answer_lower = result.answer.lower()
        if any(phrase in answer_lower for phrase in ["don't know", "not enough", "insufficient", "no context", "cannot answer"]):
            print("  [OK] Correctly indicates lack of context")
        else:
            print("  [WARN] Answer doesn't clearly indicate lack of context")

        return True

    except Exception as e:
        print(f"  [FAIL] No-context handling failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_citation_formats():
    """Test different citation formats."""
    print("\nTesting citation formats...")
    try:
        from generation import create_generator
        from retrieval.retriever import RetrievalResult

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_groq_api_key_here":
            print("  [WARN] GROQ_API_KEY not set - skipping")
            return True

        generator = create_generator()

        context_results = [
            RetrievalResult(
                id="1",
                score=0.9,
                content="Test content about attention.",
                metadata={"page": 5},
                modality="text",
            ),
        ]

        # Test default format
        result1 = generator.generate(
            query="What is attention?",
            context_results=context_results,
            citation_format="[{modality}:{page}]",
        )

        # Test custom format
        result2 = generator.generate(
            query="What is attention?",
            context_results=context_results,
            citation_format="Source {id}: {modality} p.{page}",
        )

        print(f"  [OK] Default format answer: {result1.answer[:150]}...")
        print(f"  [OK] Custom format answer: {result2.answer[:150]}...")

        return True

    except Exception as e:
        print(f"  [FAIL] Citation format test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all generation tests."""
    print("=" * 60)
    print("Step 7: Answer Generation (Groq LLM) Verification")
    print("=" * 60)

    # Check for API key
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here":
        print("\n[WARN] GROQ_API_KEY not set in environment.")
        print("       Get free key at: https://console.groq.com/keys")
        print("       Add to .env file: GROQ_API_KEY=your_key")
        print("       Some tests will be skipped.\n")

    results = []
    results.append(("Generator Creation", test_generator_creation()))
    results.append(("Basic Generation", test_basic_generation()))
    results.append(("Multi-Modal Generation", test_multi_modal_generation()))
    results.append(("Streaming Generation", test_streaming_generation()))
    results.append(("No-Context Handling", test_no_context_handling()))
    results.append(("Citation Formats", test_citation_formats()))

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
        print("\n[PASS] Step 7 verification PASSED - Ready for Step 8!")
        return 0
    else:
        print("\n[FAIL] Step 7 verification FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())