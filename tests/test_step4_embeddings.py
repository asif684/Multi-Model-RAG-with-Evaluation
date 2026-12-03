"""Test script for Step 4: Embedding Generation."""

import sys
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_embedder_loading():
    """Test embedding model loading."""
    print("Testing embedding model loading...")
    try:
        from embeddings import create_embedder

        embedder = create_embedder()

        print(f"  [OK] Model loaded: {embedder.model_name}")
        print(f"  [OK] Embedding dimension: {embedder.embedding_dim}")
        print(f"  [OK] Device: {embedder.device}")

        return embedder.embedding_dim == 384  # bge-small-en-v1.5 dimension

    except Exception as e:
        print(f"  [FAIL] Embedder loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_single_embedding():
    """Test single text embedding."""
    print("\nTesting single text embedding...")
    try:
        from embeddings import create_embedder

        embedder = create_embedder()
        text = "This is a test sentence for embedding."

        embedding = embedder.embed_single(text)

        print(f"  [OK] Embedding shape: {embedding.shape}")
        print(f"  [OK] Embedding norm: {np.linalg.norm(embedding):.4f}")

        return embedding.shape == (384,) and np.linalg.norm(embedding) > 0

    except Exception as e:
        print(f"  [FAIL] Single embedding failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_batch_embedding():
    """Test batch text embedding."""
    print("\nTesting batch text embedding...")
    try:
        from embeddings import create_embedder

        embedder = create_embedder()
        texts = [
            "The attention mechanism allows the model to focus on relevant parts of the input.",
            "Transformers use self-attention to process sequences in parallel.",
            "Multi-head attention captures different types of relationships.",
        ]

        result = embedder.embed_texts(texts)

        print(f"  [OK] Batch embeddings shape: {result.embeddings.shape}")
        print(f"  [OK] Number of texts: {len(result.texts)}")
        print(f"  [OK] Embedding dimension: {result.embedding_dim}")

        return result.embeddings.shape == (3, 384)

    except Exception as e:
        print(f"  [FAIL] Batch embedding failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_similarity():
    """Test embedding similarity computation."""
    print("\nTesting embedding similarity...")
    try:
        from embeddings import create_embedder

        embedder = create_embedder()

        # Similar texts
        text1 = "The attention mechanism in transformers"
        text2 = "Attention mechanism in transformer models"

        # Different text
        text3 = "The weather is nice today"

        emb1 = embedder.embed_single(text1)
        emb2 = embedder.embed_single(text2)
        emb3 = embedder.embed_single(text3)

        sim_similar = embedder.similarity(emb1, emb2)
        sim_different = embedder.similarity(emb1, emb3)

        print(f"  [OK] Similar texts similarity: {sim_similar:.4f}")
        print(f"  [OK] Different texts similarity: {sim_different:.4f}")

        # Similar texts should have higher similarity
        return sim_similar > sim_different

    except Exception as e:
        print(f"  [FAIL] Similarity test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_chunk_embedding():
    """Test embedding Chunk objects."""
    print("\nTesting chunk embedding...")
    try:
        from embeddings import create_embedder
        from ingestion import Chunk

        embedder = create_embedder()

        chunks = [
            Chunk(content="First chunk about attention mechanism", chunk_id="c1", metadata={"page": 1}),
            Chunk(content="Second chunk about transformer architecture", chunk_id="c2", metadata={"page": 2}),
            Chunk(content="Third chunk about training details", chunk_id="c3", metadata={"page": 3}),
        ]

        result = embedder.embed_chunks(chunks)

        print(f"  [OK] Chunk embeddings shape: {result.embeddings.shape}")
        print(f"  [OK] Metadata preserved: {len(result.metadata)} items")

        return result.embeddings.shape == (3, 384) and len(result.metadata) == 3

    except Exception as e:
        print(f"  [FAIL] Chunk embedding failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all embedding tests."""
    print("=" * 60)
    print("Step 4: Embedding Generation Verification")
    print("=" * 60)

    results = []
    results.append(("Model Loading", test_embedder_loading()))
    results.append(("Single Embedding", test_single_embedding()))
    results.append(("Batch Embedding", test_batch_embedding()))
    results.append(("Similarity", test_similarity()))
    results.append(("Chunk Embedding", test_chunk_embedding()))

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
        print("\n[PASS] Step 4 verification PASSED - Ready for Step 5!")
        return 0
    else:
        print("\n[FAIL] Step 4 verification FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())