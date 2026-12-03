"""
API module for FastAPI server.

Provides REST API endpoints for the Multi-Model RAG system.

Endpoints:
- GET /health - Health check
- POST /query - Query the RAG system
- POST /ingest - Ingest a PDF document
- POST /evaluate - Evaluate RAG quality
- GET /stats - Vector store statistics
- GET /config - Current configuration
"""

from .server import app, main

__all__ = ["app", "main"]