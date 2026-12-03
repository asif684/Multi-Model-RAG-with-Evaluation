"""Test script for Step 5: Qdrant Vector Store."""

import sys
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_qdrant_connection():
    """Test Qdrant client connection."""
    print("Testing Qdrant connection...")
    try:
        from vector_store import create_vector_store

        # Use local embedded mode
        store = create_vector_store(path="./test_qdrant_data")

        print("  [OK] Qdrant client connected")
        return True

    except Exception as e:
        print(f"  [FAIL] Qdrant connection failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_collection_creation():
    """Test collection creation."""
    print("\nTesting collection creation...")
    try:
        from vector_store import create_vector_store

        store = create_vector_store(path="./test_qdrant_data")
        info = store.get_all_collections_info()

        print(f"  [OK] Collections: {list(info.keys())}")
        for name, stats in info.items():
            print(f"       {name}: {stats['points_count']} points, {stats['vectors_count']} vectors")

        return all(k in info for k in ["text", "table", "image"])

    except Exception as e:
        print(f"  [FAIL] Collection creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_upsert_and_search():
    """Test upsert and search operations."""
    print("\nTesting upsert and search...")
    try:
        from vector_store import create_vector_store

        store = create_vector_store(path="./test_qdrant_data")

        # Create test embeddings (384-dim)
        np.random.seed(42)
        test_embeddings = np.random.randn(10, 384).astype(np.float32)
        # Normalize
        test_embeddings = test_embeddings / np.linalg.norm(test_embeddings, axis=1, keepdims=True)

        test_payloads = [
            {"text": f"Test document {i}", "page": i % 3 + 1, "source": "test"}
            for i in range(10)
        ]

        # Upsert to text collection
        count = store.upsert("text", test_embeddings.tolist(), test_payloads)
        print(f"  [OK] Upserted {count} vectors")

        # Search
        query_emb = test_embeddings[0].tolist()
        results = store.search("text", query_emb, limit=5)

        print(f"  [OK] Search returned {len(results)} results")
        for i, r in enumerate(results[:3]):
            content = r.payload.get('content', r.payload.get('text', ''))
            print(f"       {i+1}. Score: {r.score:.4f}, Page: {r.payload.get('page')}, Text: {content[:50]}...")

        # Verify top result is the same document
        assert results[0].score > 0.99, f"Expected high similarity, got {results[0].score}"
        print("  [OK] Self-similarity check passed")

        return True

    except Exception as e:
        print(f"  [FAIL] Upsert/search failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_multi_collection_search():
    """Test searching across all collections."""
    print("\nTesting multi-collection search...")
    try:
        from vector_store import create_vector_store

        store = create_vector_store(path="./test_qdrant_data")

        # Add some data to table and image collections
        np.random.seed(123)
        table_embs = np.random.randn(3, 384).astype(np.float32)
        table_embs = table_embs / np.linalg.norm(table_embs, axis=1, keepdims=True)
        store.upsert("table", table_embs.tolist(), [
            {"table_id": "t1", "page": 1, "headers": ["A", "B"]},
            {"table_id": "t2", "page": 2, "headers": ["C", "D"]},
            {"table_id": "t3", "page": 3, "headers": ["E", "F"]},
        ])

        image_embs = np.random.randn(2, 384).astype(np.float32)
        image_embs = image_embs / np.linalg.norm(image_embs, axis=1, keepdims=True)
        store.upsert("image", image_embs.tolist(), [
            {"image_id": "img1", "page": 1, "description": "Chart"},
            {"image_id": "img2", "page": 2, "description": "Diagram"},
        ])

        # Search all collections
        query_emb = np.random.randn(384).astype(np.float32)
        query_emb = query_emb / np.linalg.norm(query_emb)

        results = store.search_all_collections(query_emb.tolist(), limit=5, per_collection_limit=3)

        print(f"  [OK] Multi-collection search results:")
        for modality, modality_results in results.items():
            print(f"       {modality}: {len(modality_results)} results")

        return True

    except Exception as e:
        print(f"  [FAIL] Multi-collection search failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_filtering():
    """Test filtered search."""
    print("\nTesting filtered search...")
    try:
        from vector_store import create_vector_store

        store = create_vector_store(path="./test_qdrant_data")

        # Search with page filter
        np.random.seed(42)
        query_emb = np.random.randn(384).astype(np.float32)
        query_emb = query_emb / np.linalg.norm(query_emb)

        results = store.search(
            "text",
            query_emb.tolist(),
            limit=5,
            filter_conditions={"page": 1}
        )

        print(f"  [OK] Filtered search (page=1) returned {len(results)} results")
        for r in results:
            assert r.payload.get("page") == 1, f"Filter failed: page={r.payload.get('page')}"
        print("  [OK] Filter validation passed")

        return True

    except Exception as e:
        print(f"  [FAIL] Filtered search failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_integration_with_embeddings():
    """Test integration with embedding pipeline."""
    print("\nTesting integration with embeddings...")
    try:
        from embeddings import create_embedder
        from vector_store import create_vector_store
        from ingestion import create_chunker, IngestedDocument, Chunk

        embedder = create_embedder()
        store = create_vector_store(path="./test_qdrant_data")

        # Create test chunks with UUID IDs
        import uuid
        chunks = [
            Chunk(
                content="Attention mechanism allows models to focus on relevant parts of input.",
                chunk_id=str(uuid.uuid4()),
                metadata={"page": 1, "type": "text"}
            ),
            Chunk(
                content="Transformers use self-attention for parallel sequence processing.",
                chunk_id=str(uuid.uuid4()),
                metadata={"page": 2, "type": "text"}
            ),
            Chunk(
                content="Multi-head attention captures different relationship types.",
                chunk_id=str(uuid.uuid4()),
                metadata={"page": 3, "type": "text"}
            ),
        ]

        # Generate embeddings
        result = embedder.embed_chunks(chunks)

        # Upsert to Qdrant
        payloads = []
        for chunk, meta in zip(chunks, result.metadata):
            payload = {"content": chunk.content, **chunk.metadata}
            payloads.append(payload)

        count = store.upsert("text", result.embeddings.tolist(), payloads, ids=[c.chunk_id for c in chunks])
        print(f"  [OK] Upserted {count} embedded chunks")

        # Search with a query
        query_result = embedder.embed_texts(["How does attention work in transformers?"])
        search_results = store.search("text", query_result.embeddings[0].tolist(), limit=3)

        print(f"  [OK] Query search returned {len(search_results)} results")
        for i, r in enumerate(search_results):
            print(f"       {i+1}. Score: {r.score:.4f}, Content: {r.payload.get('content')[:60]}...")

        return True

    except Exception as e:
        print(f"  [FAIL] Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all Qdrant tests."""
    print("=" * 60)
    print("Step 5: Qdrant Vector Store Verification")
    print("=" * 60)

    results = []
    results.append(("Qdrant Connection", test_qdrant_connection()))
    results.append(("Collection Creation", test_collection_creation()))
    results.append(("Upsert & Search", test_upsert_and_search()))
    results.append(("Multi-Collection Search", test_multi_collection_search()))
    results.append(("Filtered Search", test_filtering()))
    results.append(("Embedding Integration", test_integration_with_embeddings()))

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
        print("\n[PASS] Step 5 verification PASSED - Ready for Step 6!")
        return 0
    else:
        print("\n[FAIL] Step 5 verification FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())