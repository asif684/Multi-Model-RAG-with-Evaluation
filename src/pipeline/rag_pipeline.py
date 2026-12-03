"""
End-to-End RAG Pipeline
=======================

This module provides the complete RAG pipeline integrating all components:
document ingestion, embedding generation, vector storage, multi-modal retrieval,
cross-encoder reranking, and answer generation.

Pipeline Architecture:
┌─────────────────────────────────────────────────────────────────────┐
│                         RAGPipeline                                  │
├─────────────────────────────────────────────────────────────────────┤
│  ingest_document()                                                   │
│    ├── IngestionPipeline (PDF → elements)                            │
│    ├── Embedder (text → vectors)                                     │
│    └── QdrantVectorStore (upsert by modality)                       │
├─────────────────────────────────────────────────────────────────────┤
│  query() / query_stream()                                            │
│    ├── RetrievalPipeline (RRF + optional reranking)                 │
│    │   ├── MultiModalRetriever (RRF fusion)                          │
│    │   └── CrossEncoderReranker (optional)                          │
│    └── GroqGenerator (answer + citations)                           │
└─────────────────────────────────────────────────────────────────────┘

Components (all swappable):
- IngestionPipeline: PDF → text/tables/images → chunks
- Embedder: sentence-transformers (BGE-small, 384-dim)
- QdrantVectorStore: 3 collections (text, table, image)
- RetrievalPipeline: RRF + optional CrossEncoderReranker
- GroqGenerator: LLM answer with citations

Usage:
    from pipeline import create_rag_pipeline

    rag = create_rag_pipeline()

    # Ingest document
    rag.ingest_document("document.pdf")

    # Query
    response = rag.query("What is attention?")
    print(response.answer)

    # Streaming
    for chunk in rag.query_stream("What is attention?"):
        print(chunk, end="", flush=True)
"""

from typing import List, Dict, Any, Optional, Generator
from dataclasses import dataclass, field
from pathlib import Path

from ingestion import IngestionPipeline, IngestedDocument, Chunk
from embeddings import Embedder, EmbeddingResult
from vector_store import QdrantVectorStore, SearchResult
from retrieval import MultiModalRetriever, RetrievalResult, RetrievalPipeline
from generation import GroqGenerator, GenerationResult

from config import config


@dataclass
class RAGResponse:
    """
    Complete RAG response with all metadata.

    Attributes:
        query: Original user query
        answer: Generated answer with inline citations
        citations: List of citation metadata for verification
        retrieved_context: List of RetrievalResult used as context
        metadata: Pipeline metadata (counts, models, status)
    """
    query: str
    answer: str
    citations: List[Dict[str, Any]]
    retrieved_context: List[RetrievalResult]
    metadata: Dict[str, Any] = field(default_factory=dict)


class RAGPipeline:
    """
    Complete RAG pipeline from document ingestion to answer generation.

    This class integrates all components into a unified interface:

    Ingestion Flow:
    1. IngestionPipeline parses PDF → elements (text, tables, images)
    2. Elements → chunks (TextChunker)
    3. Embedder → embeddings (384-dim)
    4. QdrantVectorStore upsert by modality

    Query Flow:
    1. RetrievalPipeline.retrieve() → multi-modal RRF + reranking
    2. GroqGenerator.generate() → answer with citations

    All components are injectable for testing and customization.

    Configuration (from config.yaml):
    - Ingestion: strategy, extract_images, extract_tables
    - Embedding: model, device, batch_size
    - Retrieval: top_k, rrf_k, rerank_top_k, rerank_alpha
    - Generation: model, temperature, max_tokens

    Example:
        rag = RAGPipeline()
        rag.ingest_document("paper.pdf")
        response = rag.query("What is the attention mechanism?")
        print(response.answer)
    """

    def __init__(
        self,
        ingestion_pipeline: Optional[IngestionPipeline] = None,
        embedder: Optional[Embedder] = None,
        vector_store: Optional[QdrantVectorStore] = None,
        retriever: Optional[MultiModalRetriever] = None,
        generator: Optional[GroqGenerator] = None,
        retrieval_pipeline: Optional[RetrievalPipeline] = None,
    ):
        """
        Initialize RAG pipeline with all components.

        All components are optional - defaults are created from config.
        This allows full customization and easy testing with mocks.

        Args:
            ingestion_pipeline: Document ingestion pipeline
            embedder: Embedding model
            vector_store: Qdrant vector store
            retriever: Multi-modal retriever
            generator: Groq answer generator
            retrieval_pipeline: Full retrieval pipeline with reranking
        """
        self.ingestion_pipeline = ingestion_pipeline or IngestionPipeline()
        self.embedder = embedder or Embedder()
        self.vector_store = vector_store or QdrantVectorStore()
        self.retriever = retriever or MultiModalRetriever(
            vector_store=self.vector_store,
            embedder=self.embedder,
        )
        self.generator = generator
        self.retrieval_pipeline = retrieval_pipeline or RetrievalPipeline(
            retriever=self.retriever,
        )

        # Try to initialize generator (requires GROQ_API_KEY)
        if self.generator is None:
            try:
                self.generator = GroqGenerator()
            except ValueError as e:
                print(f"Warning: Could not initialize generator: {e}")
                self.generator = None

    def ingest_document(
        self,
        pdf_path: str,
        document_id: Optional[str] = None,
    ) -> IngestedDocument:
        """
        Ingest a PDF document into the RAG system.

        Complete ingestion pipeline:
        1. Parse PDF → structured elements (IngestionPipeline)
        2. Chunk elements → overlapping chunks (TextChunker)
        3. Generate embeddings for all chunks (Embedder)
        4. Upsert to Qdrant by modality (QdrantVectorStore)

        Args:
            pdf_path: Path to PDF file
            document_id: Optional document identifier (defaults to filename)

        Returns:
            IngestedDocument with all chunks and metadata
        """
        if document_id is None:
            document_id = Path(pdf_path).stem

        print(f"[1/3] Ingesting document: {pdf_path}")
        doc = self.ingestion_pipeline.ingest(pdf_path, document_id)

        print(f"[2/3] Generating embeddings for {doc.total_chunks} chunks...")
        # Generate embeddings for all chunks
        all_chunks = doc.all_chunks
        texts = [c.content for c in all_chunks]
        metadatas = [c.metadata for c in all_chunks]

        # Process in batches for large documents
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_metas = metadatas[i:i+batch_size]
            batch_chunks = all_chunks[i:i+batch_size]

            # Generate embeddings for batch
            result = self.embedder.embed_texts(batch_texts, batch_metas, show_progress=False)

            # Upsert to vector store by modality
            for modality in ["text", "table", "image"]:
                modality_indices = [
                    j for j, c in enumerate(batch_chunks)
                    if c.metadata.get("element_type") == modality
                ]
                if modality_indices:
                    modality_embeddings = result.embeddings[modality_indices].tolist()
                    modality_payloads = [
                        {"content": batch_chunks[j].content, **batch_chunks[j].metadata}
                        for j in modality_indices
                    ]
                    modality_ids = [batch_chunks[j].chunk_id for j in modality_indices]

                    self.vector_store.upsert(
                        collection_type=modality,
                        embeddings=modality_embeddings,
                        payloads=modality_payloads,
                        ids=modality_ids,
                    )

        print(f"[3/3] Ingestion complete: {doc.total_chunks} chunks stored")
        return doc

    def query(
        self,
        query: str,
        top_k: int = 5,
        modalities: Optional[List[str]] = None,
        filters: Optional[Dict[str, Dict[str, Any]]] = None,
        use_reranker: bool = True,
        stream: bool = False,
    ) -> RAGResponse:
        """
        Query the RAG system and get a complete answer with citations.

        Pipeline:
        1. RetrievalPipeline.retrieve() → multi-modal RRF + optional reranking
        2. GroqGenerator.generate() → answer with citations

        Args:
            query: User question
            top_k: Number of final results
            modalities: Modalities to search ["text", "table", "image"]
            filters: Optional metadata filters per modality
            use_reranker: Enable cross-encoder reranking
            stream: Whether to stream (uses separate method)

        Returns:
            RAGResponse with answer, citations, and metadata
        """
        if not self.generator:
            raise ValueError("Generator not initialized. Set GROQ_API_KEY environment variable.")

        # Retrieve relevant context using retrieval pipeline
        self.retrieval_pipeline.use_reranker = use_reranker
        retrieved = self.retrieval_pipeline.retrieve(
            query=query,
            top_k=top_k,
            modalities=modalities,
            filters=filters,
        )

        if not retrieved:
            return RAGResponse(
                query=query,
                answer="I couldn't find any relevant information to answer your question.",
                citations=[],
                retrieved_context=[],
                metadata={"status": "no_context_found"},
            )

        # Generate answer
        if stream:
            # For streaming, collect chunks then get citations separately
            answer_gen = self.generator.generate_stream(
                query=query,
                context_results=retrieved,
            )
            answer = "".join(answer_gen)
            # Get citations from non-streaming call
            gen_result = self.generator.generate(
                query=query,
                context_results=retrieved,
            )
            citations = gen_result.citations
        else:
            gen_result = self.generator.generate(
                query=query,
                context_results=retrieved,
            )
            answer = gen_result.answer
            citations = gen_result.citations

        return RAGResponse(
            query=query,
            answer=answer,
            citations=citations,
            retrieved_context=retrieved,
            metadata={
                "num_retrieved": len(retrieved),
                "modalities": list(set(r.modality for r in retrieved)),
                "generator_model": self.generator.model if self.generator else None,
                "reranker_used": use_reranker,
            }
        )

    def query_stream(
        self,
        query: str,
        top_k: int = 5,
        modalities: Optional[List[str]] = None,
        filters: Optional[Dict[str, Dict[str, Any]]] = None,
        use_reranker: bool = True,
    ) -> Generator[str, None, RAGResponse]:
        """
        Query with streaming response.

        Yields text chunks as they're generated, then returns final RAGResponse.

        Args:
            query: User question
            top_k: Number of results to retrieve
            modalities: Modalities to search
            filters: Optional filters per modality
            use_reranker: Whether to use cross-encoder reranking

        Yields:
            Text chunks of the answer

        Returns:
            Final RAGResponse
        """
        if not self.generator:
            raise ValueError("Generator not initialized. Set GROQ_API_KEY environment variable.")

        # Retrieve
        self.retrieval_pipeline.use_reranker = use_reranker
        retrieved = self.retrieval_pipeline.retrieve(
            query=query,
            top_k=top_k,
            modalities=modalities,
            filters=filters,
        )

        if not retrieved:
            yield "I couldn't find any relevant information to answer your question."
            return RAGResponse(
                query=query,
                answer="I couldn't find any relevant information to answer your question.",
                citations=[],
                retrieved_context=[],
                metadata={"status": "no_context_found"},
            )

        # Stream answer
        answer = ""
        gen_result = None
        for chunk in self.generator.generate_stream(
            query=query,
            context_results=retrieved,
        ):
            answer += chunk
            yield chunk
            gen_result = chunk  # Last chunk has the GenerationResult

        # Get citations from non-streaming call
        citations_result = self.generator.generate(
            query=query,
            context_results=retrieved,
        )

        return RAGResponse(
            query=query,
            answer=answer,
            citations=citations_result.citations,
            retrieved_context=retrieved,
            metadata={
                "num_retrieved": len(retrieved),
                "modalities": list(set(r.modality for r in retrieved)),
                "generator_model": self.generator.model,
                "reranker_used": use_reranker,
            }
        )

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store."""
        return self.vector_store.get_all_collections_info()

    def delete_document(self, document_id: str) -> bool:
        """
        Delete a document from the vector store.

        Note: This requires storing document_id in chunk metadata.
        Currently not fully implemented - would need to scan and delete.
        """
        # Would require storing document_id in metadata
        # For now, we'd need to scan and delete
        pass


def create_rag_pipeline(**kwargs) -> RAGPipeline:
    """
    Factory function to create RAGPipeline.

    Allows dependency injection and easier testing.

    Args:
        **kwargs: Arguments passed to RAGPipeline constructor

    Returns:
        RAGPipeline instance
    """
    return RAGPipeline(**kwargs)