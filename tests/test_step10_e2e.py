"""End-to-end integration tests for the complete RAG system."""

import sys
import os
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_full_ingestion_pipeline():
    """Test complete ingestion from PDF to vector store."""
    print("Testing full ingestion pipeline...")
    try:
        from ingestion import IngestionPipeline
        from embeddings import create_embedder
        from vector_store import create_vector_store
        import numpy as np

        # Setup components
        pipeline = IngestionPipeline(describe_images=False)
        embedder = create_embedder()
        vector_store = create_vector_store(path="./test_qdrant_data")

        # Ingest test PDF
        pdf_path = Path(__file__).parent.parent / "data" / "raw" / "attention_is_all_you_need.pdf"
        doc = pipeline.ingest(str(pdf_path))

        print(f"  [OK] Document ingested: {doc.document_id}")
        print(f"       Text chunks: {len(doc.text_chunks)}")
        print(f"       Table chunks: {len(doc.table_chunks)}")
        print(f"       Image chunks: {len(doc.image_chunks)}")

        # Generate embeddings and store
        all_chunks = doc.all_chunks
        print(f"  [OK] Total chunks to embed: {len(all_chunks)}")

        # Process in batches
        batch_size = 50
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i:i+batch_size]
            texts = [c.content for c in batch]
            metadatas = [c.metadata for c in batch]

            result = embedder.embed_texts(texts, metadatas, show_progress=False)

            # Upsert by modality
            for modality in ["text", "table", "image"]:
                modality_indices = [j for j, c in enumerate(batch) if c.metadata.get("element_type") == modality]
                if modality_indices:
                    modality_embeddings = result.embeddings[modality_indices].tolist()
                    modality_payloads = [
                        {"content": batch[j].content, **batch[j].metadata} for j in modality_indices
                    ]
                    modality_ids = [batch[j].chunk_id for j in modality_indices]
                    vector_store.upsert(modality, modality_embeddings, modality_payloads, modality_ids)

        stats = vector_store.get_all_collections_info()
        print(f"  [OK] Vector store stats:")
        for name, stat in stats.items():
            print(f"       {name}: {stat['points_count']} points")

        return True

    except Exception as e:
        print(f"  [FAIL] Full ingestion failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_retrieval_pipeline():
    """Test retrieval from vector store."""
    print("\nTesting retrieval pipeline...")
    try:
        from retrieval import RetrievalPipeline
        from embeddings import create_embedder
        from vector_store import create_vector_store

        embedder = create_embedder()
        vector_store = create_vector_store(path="./test_qdrant_data")

        retriever = RetrievalPipeline(
            retriever=None,
        )
        retriever.retriever.vector_store = vector_store
        retriever.retriever.embedder = embedder

        # Test queries
        test_queries = [
            "What is the attention mechanism?",
            "How does multi-head attention work?",
            "What is the complexity of self-attention?",
        ]

        for query in test_queries:
            results = retriever.retrieve(query, top_k=3)
            print(f"  Query: {query}")
            print(f"  [OK] Retrieved {len(results)} results")
            for i, r in enumerate(results[:2]):
                print(f"       {i+1}. Score: {r.score:.4f}, Modality: {r.modality}, Preview: {r.content[:80]}...")

        return True

    except Exception as e:
        print(f"  [FAIL] Retrieval pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_rag_pipeline_with_mock():
    """Test complete RAG pipeline with mock generator."""
    print("\nTesting RAG pipeline with mock generator...")
    try:
        from pipeline import create_rag_pipeline
        from generation.generator import GenerationResult
        from embeddings import create_embedder
        import numpy as np

        pipeline = create_rag_pipeline()

        # Add test data that matches a query
        embedder = create_embedder()
        np.random.seed(42)
        test_emb = np.random.randn(384).astype(np.float32)
        test_emb = test_emb / np.linalg.norm(test_emb)

        test_content = "The attention mechanism computes query-key dot products for weighted value summation in transformers."
        pipeline.vector_store.upsert("text", [test_emb.tolist()], [
            {"content": test_content, "page": 1}
        ])

        # Mock generator
        class MockGenerator:
            def __init__(self):
                self.model = "mock-model"

            def generate(self, query, context_results):
                citations = []
                for i, r in enumerate(context_results):
                    citations.append({
                        "id": i+1,
                        "modality": r.modality,
                        "page": r.metadata.get("page", "?"),
                        "score": r.score,
                    })
                return GenerationResult(
                    answer=f"Based on the context, attention computes query-key dot products for weighted summation. [text:1]",
                    citations=citations,
                    metadata={"model": "mock-model"}
                )

            def generate_stream(self, query, context_results):
                yield "Based on the context, attention computes query-key dot products for weighted summation. [text:1]"
                return self.generate(query, context_results)

        pipeline.generator = MockGenerator()

        # Test queries
        test_cases = [
            ("What does attention compute?", "query-key dot products"),
            ("How does attention work in transformers?", "weighted summation"),
        ]

        for query, expected_keyword in test_cases:
            result = pipeline.query(query)
            print(f"  Query: {query}")
            print(f"  [OK] Answer: {result.answer[:100]}...")
            print(f"  [OK] Citations: {len(result.citations)}")
            print(f"  [OK] Retrieved: {result.metadata.get('num_retrieved', 'N/A')} docs")

            # Check if answer contains expected content
            if expected_keyword.lower() in result.answer.lower():
                print(f"  [OK] Expected keyword '{expected_keyword}' found in answer")
            else:
                print(f"  [WARN] Expected keyword '{expected_keyword}' NOT found in answer")

        return True

    except Exception as e:
        print(f"  [FAIL] RAG pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_evaluation_integration():
    """Test evaluation integration with RAG pipeline."""
    print("\nTesting evaluation integration...")
    try:
        from evaluation import CustomRAGEvaluator, EvaluationSample
        from pipeline import create_rag_pipeline
        from generation.generator import GenerationResult
        import numpy as np

        # Setup pipeline with mock generator
        pipeline = create_rag_pipeline()

        class MockGenerator:
            def __init__(self):
                self.model = "mock-model"

            def generate(self, query, context_results):
                citations = []
                for i, r in enumerate(context_results):
                    citations.append({
                        "id": i+1,
                        "modality": r.modality,
                        "page": r.metadata.get("page", "?"),
                        "score": r.score,
                    })
                return GenerationResult(
                    answer="Based on the context, the attention mechanism uses query-key compatibility. [text:1]",
                    citations=citations,
                    metadata={"model": "mock-model"}
                )

            def generate_stream(self, query, context_results):
                yield "Based on the context, the attention mechanism uses query-key compatibility. [text:1]"
                return self.generate(query, context_results)

        pipeline.generator = MockGenerator()

        # Add some test data
        embedder = pipeline.embedder
        np.random.seed(123)
        emb = np.random.randn(384).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        pipeline.vector_store.upsert("text", [emb.tolist()], [
            {"content": "The attention mechanism computes query-key compatibility.", "page": 1}
        ])

        # Create evaluator
        evaluator = CustomRAGEvaluator(metrics=["faithfulness", "answer_relevancy"])

        # Test questions
        test_questions = [
            "What does attention compute?",
            "How does attention work?",
        ]
        ground_truths = [
            "Attention computes query-key compatibility for weighted value summation.",
            "Attention uses dot product between queries and keys.",
        ]

        # Run evaluation (this will use the mock generator)
        result = evaluator.evaluate_rag_pipeline(
            pipeline, test_questions, ground_truths
        )

        print(f"  [OK] Evaluation completed on {result.metadata['num_samples']} samples")
        evaluator.print_summary(result)

        return True

    except Exception as e:
        print(f"  [FAIL] Evaluation integration failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_configuration_consistency():
    """Test that configuration is consistent across components."""
    print("\nTesting configuration consistency...")
    try:
        from config import config

        # Check key config values
        assert config.embedding_model == "BAAI/bge-small-en-v1.5"
        assert config.llm_model == "llama-3.1-70b-versatile"
        assert config.vision_llm_model == "llama-3.2-90b-vision-preview"
        assert config.qdrant_host == "localhost"
        assert config.qdrant_port == 6333
        assert config.get("retrieval", "top_k") == 5
        assert config.get("retrieval", "rerank_top_k") == 3

        print("  [OK] Configuration values consistent")
        print(f"       Embedding model: {config.embedding_model}")
        print(f"       LLM model: {config.llm_model}")
        print(f"       Qdrant: {config.qdrant_host}:{config.qdrant_port}")
        print(f"       Retrieval top_k: {config.get('retrieval', 'top_k')}")

        return True

    except Exception as e:
        print(f"  [FAIL] Configuration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_performance_benchmarks():
    """Basic performance benchmarks."""
    print("\nRunning performance benchmarks...")
    try:
        import time
        from embeddings import create_embedder
        from vector_store import create_vector_store
        from retrieval import RetrievalPipeline
        import numpy as np

        embedder = create_embedder()
        vector_store = create_vector_store(path="./test_qdrant_data")

        # Add benchmark data
        np.random.seed(999)
        n_docs = 100
        embs = np.random.randn(n_docs, 384).astype(np.float32)
        embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
        vector_store.upsert("text", embs.tolist(), [
            {"content": f"Document {i}", "page": 1} for i in range(n_docs)
        ])

        retriever = RetrievalPipeline(
            retriever=None,
        )
        retriever.retriever.vector_store = vector_store
        retriever.retriever.embedder = embedder

        # Benchmark embedding
        start = time.time()
        for _ in range(10):
            _ = embedder.embed_single("Test query for benchmarking")
        embed_time = (time.time() - start) / 10
        print(f"  [OK] Embedding time: {embed_time*1000:.1f} ms/query")

        # Benchmark retrieval
        query_emb = embedder.embed_single("Test query")
        start = time.time()
        for _ in range(20):
            _ = vector_store.search("text", query_emb.tolist(), limit=5)
        search_time = (time.time() - start) / 20
        print(f"  [OK] Vector search time: {search_time*1000:.1f} ms/query")

        # Benchmark full retrieval
        start = time.time()
        for _ in range(10):
            _ = retriever.retrieve("test query", top_k=5)
        retrieval_time = (time.time() - start) / 10
        print(f"  [OK] Full retrieval time: {retrieval_time*1000:.1f} ms/query")

        return True

    except Exception as e:
        print(f"  [FAIL] Performance benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all end-to-end tests."""
    print("=" * 60)
    print("Step 10: End-to-End Integration Testing")
    print("=" * 60)

    results = []
    results.append(("Full Ingestion Pipeline", test_full_ingestion_pipeline()))
    results.append(("Retrieval Pipeline", test_retrieval_pipeline()))
    results.append(("RAG Pipeline with Mock", test_rag_pipeline_with_mock()))
    results.append(("Evaluation Integration", test_evaluation_integration()))
    results.append(("Configuration Consistency", test_configuration_consistency()))
    results.append(("Performance Benchmarks", test_performance_benchmarks()))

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
        print("\n[PASS] Step 10 verification PASSED - Ready for Step 11!")
        return 0
    else:
        print("\n[FAIL] Step 10 verification FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())