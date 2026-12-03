"""
FastAPI Server for Multi-Model RAG System
==========================================

This module provides a REST API for the Multi-Model RAG system using FastAPI.
It exposes endpoints for querying, document ingestion, evaluation, and monitoring.

Endpoints:
    GET  /health          - Health check and config info
    POST /query           - Query the RAG system
    POST /ingest          - Ingest a PDF document (background task)
    POST /evaluate        - Evaluate RAG quality with ground truth
    GET  /stats           - Vector store statistics
    GET  /config          - Current configuration

Features:
- Async lifespan management for pipeline initialization
- CORS enabled for web frontend integration
- Background tasks for long-running ingestion
- Pydantic models for request/response validation
- Comprehensive error handling

Dependencies:
- fastapi: Modern async web framework
- uvicorn: ASGI server
- pydantic: Data validation
- uvicorn: ASGI server

Usage:
    # Start server
    python -m src.api.server
    # Or: uvicorn src.api.server:app --host 0.0.0.0 --port 8000

    # Query example
    curl -X POST http://localhost:8000/query \
         -H "Content-Type: application/json" \
         -d '{"query": "What is attention?", "top_k": 5}'
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uvicorn
from contextlib import asynccontextmanager

from pipeline import create_rag_pipeline
from evaluation import CustomRAGEvaluator
from config import config


# Global RAG pipeline instance (initialized on startup)
rag_pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.

    Handles startup and shutdown events for the FastAPI application.
    Initializes the RAG pipeline on startup.
    """
    global rag_pipeline

    # Startup: Initialize RAG pipeline
    print("Initializing RAG pipeline...")
    rag_pipeline = create_rag_pipeline()
    print("RAG pipeline initialized")

    yield  # Application runs here

    # Shutdown
    print("Shutting down...")


app = FastAPI(
    title="Multi-Model RAG API",
    description="API for querying documents with text, tables, and images using RAG",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for web frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Request/Response Models (Pydantic)
# =============================================================================

class QueryRequest(BaseModel):
    """Request model for /query endpoint."""
    query: str = Field(..., description="The question to ask")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results to retrieve")
    modalities: Optional[List[str]] = Field(default=None, description="Filter by modality: text, table, image")
    use_reranker: bool = Field(default=True, description="Whether to use cross-encoder reranking")
    stream: bool = Field(default=False, description="Whether to stream the response")


class QueryResponse(BaseModel):
    """Response model for /query endpoint."""
    query: str
    answer: str
    citations: List[Dict[str, Any]]
    metadata: Dict[str, Any]


class IngestRequest(BaseModel):
    """Request model for /ingest endpoint."""
    pdf_path: str = Field(..., description="Path to PDF file")
    doc_id: Optional[str] = Field(default=None, description="Document ID")
    describe_images: bool = Field(default=True, description="Whether to describe images")
    extract_tables: bool = Field(default=True, description="Whether to extract tables")


class IngestResponse(BaseModel):
    """Response model for /ingest endpoint."""
    document_id: str
    total_chunks: int
    text_chunks: int
    table_chunks: int
    image_chunks: int
    vector_store_stats: Dict[str, Any]


class EvaluateRequest(BaseModel):
    """Request model for /evaluate endpoint."""
    ground_truth_file: str = Field(..., description="Path to ground truth JSON file")
    questions_file: Optional[str] = Field(default=None, description="Optional file with test questions")


class EvaluateResponse(BaseModel):
    """Response model for /evaluate endpoint."""
    scores: Dict[str, float]
    metadata: Dict[str, Any]


class StatsResponse(BaseModel):
    """Response model for /stats endpoint."""
    collections: Dict[str, Dict[str, Any]]


class HealthResponse(BaseModel):
    """Response model for /health endpoint."""
    status: str
    version: str
    config: Dict[str, Any]


# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.

    Returns service status, version, and key configuration parameters.
    """
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        config={
            "embedding_model": config.embedding_model,
            "llm_model": config.llm_model,
            "qdrant_host": config.qdrant_host,
            "qdrant_port": config.qdrant_port,
            "retrieval_top_k": config.get("retrieval", "top_k"),
            "rerank_top_k": config.get("retrieval", "rerank_top_k"),
        }
    )


@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """
    Query the RAG system.

    Executes the full RAG pipeline:
    1. Multi-modal retrieval with RRF fusion
    2. Optional cross-encoder reranking
    3. Answer generation with citations

    Args:
        request: QueryRequest with question and parameters

    Returns:
        QueryResponse with answer, citations, and metadata
    """
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    # Check for Groq API key
    if not config.groq_api_key or config.groq_api_key == "your_groq_api_key_here":
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY not configured. Please set it in environment variables."
        )

    try:
        result = rag_pipeline.query(
            query=request.query,
            top_k=request.top_k,
            modalities=request.modalities,
            use_reranker=request.use_reranker,
            stream=request.stream,
        )

        return QueryResponse(
            query=result.query,
            answer=result.answer,
            citations=result.citations,
            metadata=result.metadata,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(request: IngestRequest, background_tasks: BackgroundTasks):
    """
    Ingest a PDF document into the RAG system.

    Runs ingestion as a background task to avoid blocking.
    The response returns immediately with document ID.

    Args:
        request: IngestRequest with PDF path and options
        background_tasks: FastAPI background tasks manager

    Returns:
        IngestResponse with document ID and initial stats
    """
    import os
    from pathlib import Path
    from ingestion import IngestionPipeline
    from embeddings import create_embedder
    from vector_store import create_vector_store
    import numpy as np

    if not os.path.exists(request.pdf_path):
        raise HTTPException(status_code=404, detail=f"PDF not found: {request.pdf_path}")

    doc_id = request.doc_id or Path(request.pdf_path).stem

    def ingest_task():
        """Background task for document ingestion."""
        pipeline = IngestionPipeline(
            describe_images=request.describe_images,
            extract_tables=request.extract_tables,
        )
        embedder = create_embedder()
        vector_store = create_vector_store()

        doc = pipeline.ingest(request.pdf_path, doc_id)

        all_chunks = doc.all_chunks
        batch_size = 50

        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i:i+batch_size]
            texts = [c.content for c in batch]
            metadatas = [c.metadata for c in batch]

            result = embedder.embed_texts(texts, metadatas, show_progress=False)

            for modality in ["text", "table", "image"]:
                modality_indices = [
                    j for j, c in enumerate(batch)
                    if c.metadata.get("element_type") == modality
                ]
                if modality_indices:
                    modality_embeddings = result.embeddings[modality_indices].tolist()
                    modality_payloads = [
                        {"content": batch[j].content, **batch[j].metadata}
                        for j in modality_indices
                    ]
                    modality_ids = [batch[j].chunk_id for j in modality_indices]
                    vector_store.upsert(modality, modality_embeddings, modality_payloads, modality_ids)

    background_tasks.add_task(ingest_task)

    return IngestResponse(
        document_id=doc_id,
        total_chunks=0,  # Will be updated after background task
        text_chunks=0,
        table_chunks=0,
        image_chunks=0,
        vector_store_stats={},
    )


@app.post("/evaluate", response_model=EvaluateResponse)
async def evaluate_rag(request: EvaluateRequest):
    """
    Evaluate the RAG system using ground truth.

    Runs the full RAG pipeline on test questions and computes
    RAGAS metrics (faithfulness, relevancy, precision, recall).

    Args:
        request: EvaluateRequest with ground truth file path

    Returns:
        EvaluateResponse with metric scores
    """
    import json

    if not os.path.exists(request.ground_truth_file):
        raise HTTPException(status_code=404, detail=f"Ground truth file not found: {request.ground_truth_file}")

    with open(request.ground_truth_file, 'r') as f:
        ground_truths = json.load(f)

    test_questions = [item["question"] for item in ground_truths]
    gt_answers = [item["ground_truth"] for item in ground_truths]

    evaluator = CustomRAGEvaluator()
    result = evaluator.evaluate_rag_pipeline(rag_pipeline, test_questions, gt_answers)

    return EvaluateResponse(
        scores=result.scores,
        metadata=result.metadata,
    )


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get vector store statistics.

    Returns statistics for all three collections (text, table, image).
    """
    from vector_store import create_vector_store

    vector_store = create_vector_store()
    info = vector_store.get_all_collections_info()

    return StatsResponse(collections=info)


@app.get("/config")
async def get_config():
    """
    Get current configuration.

    Returns all configuration parameters from config.yaml and environment.
    """
    return {
        "embedding_model": config.embedding_model,
        "llm_model": config.llm_model,
        "vision_llm_model": config.vision_llm_model,
        "reranker_model": config.reranker_model,
        "qdrant_host": config.qdrant_host,
        "qdrant_port": config.qdrant_port,
        "retrieval": config.get_section("retrieval"),
        "chunking": config.get_section("chunking"),
        "ingestion": config.get_section("ingestion"),
    }


def main():
    """Run the API server with uvicorn."""
    uvicorn.run(
        "src.api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()