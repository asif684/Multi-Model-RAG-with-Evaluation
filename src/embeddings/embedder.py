"""
Embedding Generation Module
===========================

This module provides embedding generation using sentence-transformers.
It wraps the SentenceTransformer library to generate vector embeddings
for text chunks, enabling semantic search in the vector database.

Key Features:
- Configurable model (default: BAAI/bge-small-en-v1.5, 384-dim)
- Device selection (CPU, CUDA, MPS)
- Batch processing for efficiency
- Automatic L2 normalization for cosine similarity
- Empty text filtering
- Chunk embedding convenience method

Model Information:
- Default: BAAI/bge-small-en-v1.5
- Dimensions: 384
- Language: English
- License: MIT
- Good balance of speed/quality for retrieval

Dependencies:
- sentence-transformers: Embedding models
- numpy: Array operations
- torch: Backend (auto-detected)

Usage:
    from embeddings import create_embedder

    embedder = create_embedder()

    # Embed a list of texts
    result = embedder.embed_texts(["text1", "text2"])

    # Embed a single query
    query_emb = embedder.embed_single("What is attention?")

    # Embed Chunk objects
    result = embedder.embed_chunks(chunks)
"""

import os
from typing import List, Optional, Union, Dict, Any
from dataclasses import dataclass
import numpy as np
from sentence_transformers import SentenceTransformer

from config import config


@dataclass
class EmbeddingResult:
    """
    Result container for embedding generation.

    Attributes:
        embeddings: NumPy array of shape (n_texts, embedding_dim)
        texts: List of input texts (filtered, non-empty)
        metadata: List of metadata dicts aligned with texts
        model_name: Name of the embedding model used
        embedding_dim: Dimensionality of embeddings
    """
    embeddings: np.ndarray  # Shape: (n_texts, embedding_dim)
    texts: List[str]
    metadata: List[Dict[str, Any]]
    model_name: str
    embedding_dim: int


class Embedder:
    """
    Generates embeddings using sentence-transformers library.

    This class wraps SentenceTransformer to provide a clean interface
    for generating embeddings with proper error handling, batching,
    and metadata management.

    The default model (bge-small-en-v1.5) produces 384-dimensional
    embeddings suitable for cosine similarity search.

    Example:
        embedder = Embedder()
        result = embedder.embed_texts(["Hello world", "How are you?"])
        # result.embeddings.shape == (2, 384)
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        cache_folder: Optional[str] = None,
    ):
        """
        Initialize the embedder with model configuration.

        Args:
            model_name: HuggingFace model name (default from config: BAAI/bge-small-en-v1.5)
            device: Compute device - "cpu", "cuda", "mps" (default from config)
            batch_size: Batch size for encoding (default: 32)
            normalize_embeddings: L2 normalize embeddings for cosine similarity (default: True)
            cache_folder: Custom cache directory for model weights
        """
        self.model_name = model_name or config.embedding_model
        self.device = device or config.embedding_device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.cache_folder = cache_folder

        print(f"Loading embedding model: {self.model_name} on {self.device}")
        # Load model - downloads on first use, caches locally
        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            cache_folder=self.cache_folder,
        )
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.embedding_dim}")

    def embed_texts(
        self,
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        show_progress: bool = True,
    ) -> EmbeddingResult:
        """
        Generate embeddings for a list of texts.

        This is the main embedding method. It filters empty texts,
        processes in batches, and returns aligned embeddings + metadata.

        Args:
            texts: List of text strings to embed
            metadata: Optional metadata list aligned with texts
            show_progress: Whether to show tqdm progress bar

        Returns:
            EmbeddingResult with embeddings array and metadata
        """
        if not texts:
            # Return empty result with correct shape
            return EmbeddingResult(
                embeddings=np.array([]).reshape(0, self.embedding_dim),
                texts=[],
                metadata=metadata or [],
                model_name=self.model_name,
                embedding_dim=self.embedding_dim,
            )

        # Filter out empty/whitespace-only texts
        valid_texts = []
        valid_metadata = []
        for i, text in enumerate(texts):
            if text and text.strip():
                valid_texts.append(text.strip())
                if metadata and i < len(metadata):
                    valid_metadata.append(metadata[i])
                else:
                    valid_metadata.append({})

        if not valid_texts:
            return EmbeddingResult(
                embeddings=np.array([]).reshape(0, self.embedding_dim),
                texts=[],
                metadata=[],
                model_name=self.model_name,
                embedding_dim=self.embedding_dim,
            )

        # Generate embeddings using SentenceTransformer
        # normalize_embeddings=True ensures L2 norm = 1 for cosine similarity
        embeddings = self.model.encode(
            valid_texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )

        return EmbeddingResult(
            embeddings=embeddings,
            texts=valid_texts,
            metadata=valid_metadata,
            model_name=self.model_name,
            embedding_dim=self.embedding_dim,
        )

    def embed_single(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text string.

        Convenience method for single query embedding.

        Args:
            text: Single text string

        Returns:
            1D numpy array of shape (embedding_dim,)
        """
        result = self.embed_texts([text], show_progress=False)
        return result.embeddings[0] if len(result.embeddings) > 0 else np.array([])

    def similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.

        Assumes embeddings are L2-normalized (default with normalize_embeddings=True).

        Args:
            emb1: First embedding vector
            emb2: Second embedding vector

        Returns:
            Cosine similarity in range [-1, 1]
        """
        # For normalized embeddings, dot product = cosine similarity
        return float(np.dot(emb1, emb2))

    def embed_chunks(self, chunks: List[Any]) -> EmbeddingResult:
        """
        Embed a list of Chunk objects.

        Convenience method that extracts content and metadata from
        Chunk objects and generates embeddings.

        Args:
            chunks: List of Chunk objects with .content and .metadata

        Returns:
            EmbeddingResult with embeddings aligned to chunks
        """
        texts = [chunk.content for chunk in chunks]
        metadata = [chunk.metadata for chunk in chunks]
        return self.embed_texts(texts, metadata)


def create_embedder(**kwargs) -> Embedder:
    """
    Factory function to create Embedder instance.

    Allows dependency injection and easier testing.

    Args:
        **kwargs: Arguments passed to Embedder constructor

    Returns:
        Embedder instance
    """
    return Embedder(**kwargs)