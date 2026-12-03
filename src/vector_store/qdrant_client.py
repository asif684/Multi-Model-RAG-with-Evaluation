"""
Qdrant Vector Store Client
==========================

This module provides a high-level interface to Qdrant vector database
for multi-modal RAG. It manages three separate collections for text,
tables, and images, and provides search, upsert, and filtering operations.

Key Features:
- Three modality-specific collections (text, table, image)
- Dual mode: embedded (local) or server (remote)
- Automatic collection creation
- Metadata filtering (page, document_id, etc.)
- Multi-collection search with unified API
- Scroll/pagination support
- In-memory fallback if local storage fails

Architecture:
- 3 Collections: text_chunks, table_chunks, image_chunks
- Vector size: 384 (matches BGE-small embedding)
- Distance: Cosine similarity
- Payload: content, metadata (page, source, etc.)

Dependencies:
- qdrant-client: Official Python client
- config: Configuration management

Usage:
    from vector_store import create_vector_store

    # Local embedded mode (default)
    store = create_vector_store(path="./qdrant_data")

    # Or server mode
    store = create_vector_store(host="localhost", port=6333)

    # Upsert embeddings
    store.upsert("text", embeddings, payloads)

    # Search
    results = store.search("text", query_vector, limit=5)

    # Multi-collection search
    results = store.search_all_collections(query_vector)
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass
import uuid
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

from config import config


@dataclass
class SearchResult:
    """
    Result from vector similarity search.

    Attributes:
        id: Unique point ID in Qdrant
        score: Similarity score (0-1 for cosine, higher = more similar)
        payload: Stored metadata (content, page, source, etc.)
        vector: Optional vector data (if requested)
    """
    id: str
    score: float
    payload: Dict[str, Any]
    vector: Optional[List[float]] = None


class QdrantVectorStore:
    """
    Qdrant vector store wrapper for multi-modal RAG.

    This class manages three separate collections for different modalities:
    - text_chunks: Text and table chunks
    - table_chunks: Table markdown chunks
    - image_chunks: Image description chunks

    Supports two deployment modes:
    1. Embedded (local): Stores data in local directory
    2. Server: Connects to remote Qdrant instance

    Collections are created automatically on first use.

    Configuration (from config.yaml):
    - vector_size: 384 (matches BGE-small embedding)
    - distance: Cosine similarity
    - Collections: text_chunks, table_chunks, image_chunks

    Example:
        store = QdrantVectorStore(path="./qdrant_data")

        # Upsert
        store.upsert("text", embeddings, payloads)

        # Search single collection
        results = store.search("text", query_vector, limit=5)

        # Search all collections
        all_results = store.search_all_collections(query_vector)
    """

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        path: Optional[str] = None,
        api_key: Optional[str] = None,
        https: bool = False,
        vector_size: int = 384,
        distance: str = "Cosine",
    ):
        """
        Initialize Qdrant client and create collections.

        Args:
            host: Qdrant server host (for server mode)
            port: Qdrant server port (for server mode)
            path: Local path for embedded mode (alternative to host/port)
            api_key: API key if authentication enabled
            https: Use HTTPS for server connection
            vector_size: Embedding dimensionality (default: 384 for BGE-small)
            distance: Distance metric - "Cosine", "Euclid", or "Dot"
        """
        self.vector_size = vector_size
        self.distance = Distance.COSINE if distance == "Cosine" else Distance.DOT

        # Collection names from config (with defaults)
        self.collections = {
            "text": config.get("qdrant", "collections", {}).get("text", "text_chunks"),
            "table": config.get("qdrant", "collections", {}).get("table", "table_chunks"),
            "image": config.get("qdrant", "collections", {}).get("image", "image_chunks"),
        }

        # Initialize Qdrant client based on provided parameters
        if path:
            # Local embedded mode - stores data in filesystem
            self.client = QdrantClient(path=path)
            print(f"Qdrant client initialized in local mode: {path}")
        elif host and port:
            # Server mode - connect to remote Qdrant
            self.client = QdrantClient(
                host=host,
                port=port,
                api_key=api_key,
                https=https,
            )
            print(f"Qdrant client connected to {host}:{port}")
        else:
            # Default: local embedded mode with fallback
            local_path = "./qdrant_data"
            Path(local_path).mkdir(parents=True, exist_ok=True)
            try:
                self.client = QdrantClient(path=local_path)
                print(f"Qdrant client initialized in local mode: {local_path}")
            except Exception as e:
                print(f"Warning: Could not initialize local Qdrant at {local_path}: {e}")
                # Fallback to in-memory mode (data lost on restart)
                self.client = QdrantClient(location=":memory:")
                print("Qdrant client initialized in memory mode")

        # Ensure collections exist
        self._create_collections()

    def _create_collections(self):
        """
        Create collections for each modality if they don't exist.

        Called automatically on initialization. Creates collections with
        proper vector configuration (size, distance metric).
        """
        for modality, collection_name in self.collections.items():
            try:
                # Check if collection already exists
                self.client.get_collection(collection_name)
                print(f"Collection '{collection_name}' already exists")
            except Exception:
                # Create new collection
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=self.distance,
                    ),
                )
                print(f"Created collection: {collection_name}")

    def upsert(
        self,
        collection_type: str,
        embeddings: List[List[float]],
        payloads: List[Dict[str, Any]],
        ids: Optional[List[str]] = None,
    ) -> int:
        """
        Upsert (insert or update) vectors into a collection.

        Args:
            collection_type: Modality - "text", "table", or "image"
            embeddings: List of embedding vectors (list of float lists)
            payloads: List of metadata dictionaries aligned with embeddings
            ids: Optional custom IDs (auto-generated UUIDs if not provided)

        Returns:
            Number of points upserted

        Example:
            store.upsert("text", [[0.1]*384, [0.2]*384],
                        [{"content": "text1"}, {"content": "text2"}])
        """
        collection_name = self.collections.get(collection_type)
        if not collection_name:
            raise ValueError(f"Unknown collection type: {collection_type}")

        # Auto-generate UUIDs if not provided
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in range(len(embeddings))]

        # Build PointStruct objects for Qdrant
        points = [
            PointStruct(
                id=id_,
                vector=emb,
                payload=payload,
            )
            for id_, emb, payload in zip(ids, embeddings, payloads)
        ]

        # Batch upsert
        self.client.upsert(
            collection_name=collection_name,
            points=points,
        )

        return len(points)

    def search(
        self,
        collection_type: str,
        query_vector: List[float],
        limit: int = 10,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Search for similar vectors in a single collection.

        Args:
            collection_type: Modality - "text", "table", or "image"
            query_vector: Query embedding vector
            limit: Maximum number of results to return
            score_threshold: Minimum similarity score (0-1)
            filter_conditions: Optional metadata filters (e.g., {"page": 1})

        Returns:
            List of SearchResult objects sorted by similarity (highest first)

        Example:
            results = store.search("text", query_emb, limit=5,
                                 filter_conditions={"page": 1})
        """
        collection_name = self.collections.get(collection_type)
        if not collection_name:
            raise ValueError(f"Unknown collection type: {collection_type}")

        # Build metadata filter if provided
        query_filter = None
        if filter_conditions:
            conditions = []
            for key, value in filter_conditions.items():
                conditions.append(
                    FieldCondition(key=key, match=MatchValue(value=value))
                )
            if conditions:
                query_filter = Filter(must=conditions)

        # Execute search
        results = self.client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=query_filter,
            with_payload=True,
            with_vectors=False,
        )

        # Convert to SearchResult objects
        return [
            SearchResult(
                id=str(r.id),
                score=r.score,
                payload=r.payload,
            )
            for r in results
        ]

    def search_all_collections(
        self,
        query_vector: List[float],
        limit: int = 10,
        score_threshold: Optional[float] = None,
        per_collection_limit: Optional[int] = None,
    ) -> Dict[str, List[SearchResult]]:
        """
        Search across all three collections simultaneously.

        Convenience method for multi-modal retrieval. Searches text,
        table, and image collections and returns combined results.

        Args:
            query_vector: Query embedding vector
            limit: Total result limit across all collections
            score_threshold: Minimum similarity score
            per_collection_limit: Results per collection (default: limit)

        Returns:
            Dictionary mapping modality to SearchResult lists
        """
        per_limit = per_collection_limit or limit
        results = {}

        for modality in ["text", "table", "image"]:
            try:
                modality_results = self.search(
                    collection_type=modality,
                    query_vector=query_vector,
                    limit=per_limit,
                    score_threshold=score_threshold,
                )
                results[modality] = modality_results
            except Exception as e:
                print(f"Warning: Search failed for {modality}: {e}")
                results[modality] = []

        return results

    def delete(self, collection_type: str, ids: List[str]) -> bool:
        """
        Delete points by IDs from a collection.

        Args:
            collection_type: Modality - "text", "table", or "image"
            ids: List of point IDs to delete

        Returns:
            True if successful
        """
        collection_name = self.collections.get(collection_type)
        if not collection_name:
            raise ValueError(f"Unknown collection type: {collection_type}")

        self.client.delete(
            collection_name=collection_name,
            points_selector=models.PointIdsList(points=ids),
        )
        return True

    def get_collection_info(self, collection_type: str) -> Dict[str, Any]:
        """
        Get statistics for a collection.

        Args:
            collection_type: Modality - "text", "table", or "image"

        Returns:
            Dictionary with collection statistics
        """
        collection_name = self.collections.get(collection_type)
        if not collection_name:
            raise ValueError(f"Unknown collection type: {collection_type}")

        info = self.client.get_collection(collection_name)
        return {
            "name": collection_name,
            "vectors_count": info.vectors_count,
            "points_count": info.points_count,
            "status": info.status,
        }

    def get_all_collections_info(self) -> Dict[str, Dict[str, Any]]:
        """
        Get statistics for all collections.

        Returns:
            Dictionary mapping modality to collection stats
        """
        return {
            modality: self.get_collection_info(modality)
            for modality in ["text", "table", "image"]
        }

    def scroll(
        self,
        collection_type: str,
        limit: int = 100,
        offset: Optional[int] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Scroll through collection points with pagination.

        Useful for iterating through all points in a collection.

        Args:
            collection_type: Modality - "text", "table", or "image"
            limit: Points per page
            offset: Pagination offset
            filter_conditions: Optional metadata filters

        Returns:
            List of SearchResult objects
        """
        collection_name = self.collections.get(collection_type)
        if not collection_name:
            raise ValueError(f"Unknown collection type: {collection_type}")

        # Build filter
        query_filter = None
        if filter_conditions:
            conditions = []
            for key, value in filter_conditions.items():
                conditions.append(
                    FieldCondition(key=key, match=MatchValue(value=value))
                )
            if conditions:
                query_filter = Filter(must=conditions)

        # Scroll through collection
        results, next_offset = self.client.scroll(
            collection_name=collection_name,
            limit=limit,
            offset=offset,
            with_payload=True,
            with_vectors=False,
            scroll_filter=query_filter,
        )

        return [
            SearchResult(
                id=str(r.id),
                score=1.0,
                payload=r.payload,
            )
            for r in results
        ]


def create_vector_store(**kwargs) -> QdrantVectorStore:
    """
    Factory function to create QdrantVectorStore instance.

    Allows dependency injection and easier testing.

    Args:
        **kwargs: Arguments passed to QdrantVectorStore constructor

    Returns:
        QdrantVectorStore instance
    """
    return QdrantVectorStore(**kwargs)