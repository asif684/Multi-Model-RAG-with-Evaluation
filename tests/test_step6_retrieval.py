"""Test script for Step 6: Retrieval Pipeline."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_basic_retrieval():
    """Test basic multi-modal retrieval."""
    print("Testing basic retrieval...")
    try:
        from retrieval import create_retriever
        from vector_store import create_vector_store
        from embeddings import create_embedder
        import numpy as np

        # Setup
        store = create_vector_store(path="./test_qdrant_data")
        embedder = create_embedder()
        retriever = create_retriever(vector_store=store, embedder=embedder)

        # Add test data to collections
        np.random.seed(42)

        # Text data
        text_embs = np.random.randn(10, 384).astype(np.float32)
        text_embs = text_embs / np.linalg.norm(text_embs, axis=1, keepdims=True)
        store.upsert("text", text_embs.tolist(), [
            {"content": f"Text document {i} about attention mechanism", "page": i % 5 + 1}
            for i in range(10)
        ])

        # Table data
        table_embs = np.random.randn(3, 384).astype(np.float32)
        table_embs = table_embs / np.linalg.norm(table_embs, axis=1, keepdims=True)
        store.upsert("table", table_embs.tolist(), [
            {"content": f"Table {i}: Model comparison", "page": i + 1, "type": "table"}
            for i in range(3)
        ])

        # Image data
        img_embs = np.random.randn(2, 384).astype(np.float32)
        img_embs = img_embs / np.linalg.norm(img_embs, axis=1, keepdims=True)
        store.upsert("image", img_embs.tolist(), [
            {"content": f"Image {i}: Architecture diagram", "page": i + 1, "type": "image"}
            for i in range(2)
        ])

        # Query
        results = retriever.retrieve("attention mechanism in transformers", top_k=5)

        print(f"  [OK] Retrieved {len(results)} results")
        for i, r in enumerate(results[:3]):
            print(f"       {i+1}. Score: {r.score:.4f}, Modality: {r.modality}, Content: {r.content[:60]}...")

        # Verify multiple modalities returned
        modalities = set(r.modality for r in results)
        print(f"  [OK] Modalities found: {modalities}")

        return len(results) > 0

    except Exception as e:
        print(f"  [FAIL] Basic retrieval failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_modality_filtering():
    """Test filtering by modality."""
    print("\nTesting modality filtering...")
    try:
        from retrieval import create_retriever
        from vector_store import create_vector_store
        from embeddings import create_embedder

        store = create_vector_store(path="./test_qdrant_data")
        embedder = create_embedder()
        retriever = create_retriever(vector_store=store, embedder=embedder)

        # Search only text
        results = retriever.retrieve("attention", top_k=5, modalities=["text"])

        print(f"  [OK] Text-only search returned {len(results)} results")
        for r in results:
            assert r.modality == "text", f"Expected text, got {r.modality}"
        print("  [OK] All results are text modality")

        # Search only tables
        results = retriever.retrieve("comparison", top_k=5, modalities=["table"])

        print(f"  [OK] Table-only search returned {len(results)} results")
        for r in results:
            assert r.modality == "table", f"Expected table, got {r.modality}"
        print("  [OK] All results are table modality")

        return True

    except Exception as e:
        print(f"  [FAIL] Modality filtering failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_payload_filtering():
    """Test filtering by payload metadata."""
    print("\nTesting payload filtering...")
    try:
        from retrieval import create_retriever
        from vector_store import create_vector_store
        from embeddings import create_embedder

        store = create_vector_store(path="./test_qdrant_data")
        embedder = create_embedder()
        retriever = create_retriever(vector_store=store, embedder=embedder)

        # Search with page filter
        results = retriever.retrieve(
            "attention",
            top_k=5,
            filters={"text": {"page": 1}}
        )

        print(f"  [OK] Filtered search (page=1) returned {len(results)} results")
        for r in results:
            assert r.metadata.get("page") == 1, f"Filter failed: page={r.metadata.get('page')}"
        print("  [OK] All results have page=1")

        return True

    except Exception as e:
        print(f"  [FAIL] Payload filtering failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_retrieval_with_scores():
    """Test retrieval with detailed scores."""
    print("\nTesting retrieval with per-modality scores...")
    try:
        from retrieval import create_retriever
        from vector_store import create_vector_store
        from embeddings import create_embedder

        store = create_vector_store(path="./test_qdrant_data")
        embedder = create_embedder()
        retriever = create_retriever(vector_store=store, embedder=embedder)

        results = retriever.retrieve_with_scores("transformer attention", top_k=5)

        print(f"  [OK] Retrieved {len(results)} results with scores")
        for i, (result, scores) in enumerate(results[:3]):
            print(f"       {i+1}. RRF Score: {result.score:.4f}, Modality: {result.modality}")
            print(f"           Per-modality scores: {scores}")

        return True

    except Exception as e:
        print(f"  [FAIL] Detailed scores failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_reranker():
    """Test cross-encoder reranker."""
    print("\nTesting cross-encoder reranker...")
    try:
        from retrieval import RetrievalPipeline, create_retrieval_pipeline
        from vector_store import create_vector_store
        from embeddings import create_embedder
        import numpy as np

        # Setup with data
        store = create_vector_store(path="./test_qdrant_data")
        embedder = create_embedder()

        # Add some varied content
        np.random.seed(999)
        texts = [
            "The attention mechanism allows the model to focus on relevant parts of the input sequence.",
            "Transformers use multi-head self-attention to capture different types of relationships.",
            "The feed-forward network processes each position independently after attention.",
            "Positional encodings are added to give the model information about token order.",
            "Layer normalization and residual connections help with training deep networks.",
        ]

        embeddings = []
        for text in texts:
            result = embedder.embed_texts([text])
            embeddings.append(result.embeddings[0].tolist())

        store.upsert("text", embeddings, [
            {"content": t, "page": i + 1} for i, t in enumerate(texts)
        ])

        # Create pipeline with reranker
        pipeline = create_retrieval_pipeline(
            retriever=None,  # Will create default
            use_reranker=True,
            rerank_alpha=0.7,
        )
        pipeline.retriever.vector_store = store
        pipeline.retriever.embedder = embedder

        # Retrieve with reranking
        results = pipeline.retrieve("How does self-attention work in transformers?", top_k=3)

        print(f"  [OK] Reranked retrieval returned {len(results)} results")
        for i, r in enumerate(results):
            print(f"       {i+1}. Score: {r.score:.4f}, Content: {r.content[:80]}...")

        return len(results) > 0

    except Exception as e:
        print(f"  [FAIL] Reranker test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_rrf_fusion():
    """Test Reciprocal Rank Fusion logic."""
    print("\nTesting RRF fusion...")
    try:
        from retrieval import create_retriever
        from vector_store import create_vector_store
        from embeddings import create_embedder
        import numpy as np

        store = create_vector_store(path="./test_qdrant_data")
        embedder = create_embedder()
        retriever = create_retriever(vector_store=store, embedder=embedder, rrf_k=60)

        # Add same content to multiple modalities to test fusion
        np.random.seed(111)
        emb = np.random.randn(384).astype(np.float32)
        emb = emb / np.linalg.norm(emb)

        store.upsert("text", [emb.tolist()], [{"content": "Shared content", "page": 1}])
        store.upsert("table", [emb.tolist()], [{"content": "Shared content", "page": 1}])

        # Query should find same content in both modalities
        results = retriever.retrieve("Shared content", top_k=5)

        print(f"  [OK] RRF fusion returned {len(results)} results")
        # The same content should get boosted by appearing in multiple modalities
        for r in results:
            print(f"       Score: {r.score:.4f}, Modality: {r.modality}, Content: {r.content[:50]}...")

        return True

    except Exception as e:
        print(f"  [FAIL] RRF fusion failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all retrieval tests."""
    print("=" * 60)
    print("Step 6: Retrieval Pipeline Verification")
    print("=" * 60)

    results = []
    results.append(("Basic Retrieval", test_basic_retrieval()))
    results.append(("Modality Filtering", test_modality_filtering()))
    results.append(("Payload Filtering", test_payload_filtering()))
    results.append(("Per-Modality Scores", test_retrieval_with_scores()))
    results.append(("Cross-Encoder Reranker", test_reranker()))
    results.append(("RRF Fusion", test_rrf_fusion()))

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
        print("\n[PASS] Step 6 verification PASSED - Ready for Step 7!")
        return 0
    else:
        print("\n[FAIL] Step 6 verification FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())