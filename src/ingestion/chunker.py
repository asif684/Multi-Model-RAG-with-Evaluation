"""
Text Chunking Module
====================

This module handles text chunking with configurable overlap for RAG systems.
It uses LangChain's RecursiveCharacterTextSplitter for intelligent splitting
that respects document structure (paragraphs, sentences, words).

Key Features:
- Configurable chunk size and overlap
- Recursive splitting (paragraphs → sentences → words → characters)
- Metadata preservation and enrichment
- Support for chunking parsed PDF elements (text, tables, images)
- Small chunk merging to avoid tiny fragments
- Token count estimation

Dependencies:
- langchain_text_splitters: RecursiveCharacterTextSplitter
- config: Configuration management

Usage:
    from ingestion import TextChunker, create_chunker

    # Create chunker with defaults from config
    chunker = create_chunker()

    # Chunk plain text
    chunks = chunker.chunk_text("Long document text...")

    # Chunk parsed PDF elements
    chunks = chunker.chunk_elements(parsed_elements)
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import config


@dataclass
class Chunk:
    """
    Represents a text chunk with metadata for RAG systems.

    This is the fundamental unit of retrieval. Each chunk contains
    content text, unique identifier, metadata for filtering/citations,
    and position information.

    Attributes:
        content: The actual text content of the chunk
        chunk_id: Unique identifier for this chunk
        metadata: Dictionary with source info (page, element type, etc.)
        start_char: Start character offset in original document
        end_char: End character offset in original document
        token_count: Estimated token count (for LLM context budgeting)
    """
    content: str
    chunk_id: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    start_char: int = 0
    end_char: int = 0
    token_count: int = 0


class TextChunker:
    """
    Chunks text with configurable overlap for RAG applications.

    Uses LangChain's RecursiveCharacterTextSplitter which splits text
    hierarchically:
    1. First by paragraphs (double newlines)
    2. Then by single newlines
    3. Then by sentences (". ")
    4. Then by words (" ")
    5. Finally by characters ("")

    This preserves semantic boundaries better than fixed-size chunking.

    Configuration (from config.yaml):
    - chunk_size: Maximum characters per chunk (default: 512)
    - chunk_overlap: Overlap between adjacent chunks (default: 50)
    - min_chunk_size: Minimum chunk size to keep (default: 100)
    - separators: Split hierarchy (default: ["\\n\\n", "\\n", ". ", " ", ""])

    Example:
        chunker = TextChunker(chunk_size=512, chunk_overlap=50)
        chunks = chunker.chunk_text("Long document...")
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        min_chunk_size: Optional[int] = None,
        separators: Optional[List[str]] = None,
    ):
        """
        Initialize the text chunker with configuration.

        Args:
            chunk_size: Maximum chunk size in characters (default from config: 512)
            chunk_overlap: Overlap between adjacent chunks in characters (default: 50)
            min_chunk_size: Minimum chunk size to keep (default: 100)
            separators: List of separators for recursive splitting in priority order
                       (default from config: ["\\n\\n", "\\n", ". ", " ", ""])
        """
        # Load defaults from config if not provided
        self.chunk_size = chunk_size or config.get("chunking", "chunk_size", 512)
        self.chunk_overlap = chunk_overlap or config.get("chunking", "chunk_overlap", 50)
        self.min_chunk_size = min_chunk_size or config.get("chunking", "min_chunk_size", 100)
        self.separators = separators or config.get("chunking", "separators",
            ["\n\n", "\n", ". ", " ", ""])

        # Initialize LangChain's recursive splitter
        # keep_separator=True keeps the separator with the chunk (better context)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,           # Use character count
            separators=self.separators,    # Split hierarchy
            keep_separator=True,           # Keep separators for context
        )

    def chunk_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        chunk_id_prefix: str = "chunk",
    ) -> List[Chunk]:
        """
        Chunk a single text string into overlapping chunks.

        This is the core chunking method. It splits text using the
        recursive splitter, tracks character positions for citation,
        and attaches metadata to each chunk.

        Args:
            text: Text content to chunk
            metadata: Base metadata to attach to all chunks (page, source, etc.)
            chunk_id_prefix: Prefix for generated chunk IDs

        Returns:
            List of Chunk objects with content, metadata, and positions
        """
        if not text or not text.strip():
            return []

        base_metadata = metadata or {}
        # Split text using recursive splitter
        chunks = self.splitter.split_text(text)

        result = []
        char_offset = 0  # Track position in original text

        for i, chunk_text in enumerate(chunks):
            # Find actual position in original text (handles duplicates)
            start_idx = text.find(chunk_text, char_offset)
            if start_idx == -1:
                start_idx = char_offset
            end_idx = start_idx + len(chunk_text)
            char_offset = end_idx

            # Skip chunks that are too small (likely fragments)
            if len(chunk_text.strip()) < self.min_chunk_size:
                continue

            # Build chunk metadata
            chunk_metadata = base_metadata.copy()
            chunk_metadata.update({
                "chunk_index": i,
                "total_chunks": len(chunks),
            })

            result.append(Chunk(
                content=chunk_text.strip(),
                chunk_id=f"{chunk_id_prefix}_{i}",
                metadata=chunk_metadata,
                start_char=start_idx,
                end_char=end_idx,
                token_count=self._estimate_tokens(chunk_text),
            ))

        return result

    def chunk_elements(
        self,
        elements: List[Any],
        chunk_id_prefix: str = "chunk",
    ) -> List[Chunk]:
        """
        Chunk a list of parsed PDF elements (from PDFParser).

        This method handles multi-modal elements differently:
        - Text elements: Chunk normally with overlap
        - Table elements: Chunk the Markdown content
        - Image elements: Keep as single chunk (base64 or description)

        Args:
            elements: List of ParsedElement objects from PDFParser
            chunk_id_prefix: Prefix for chunk IDs

        Returns:
            List of Chunk objects ready for embedding and storage
        """
        all_chunks = []
        global_index = 0  # Unique index across all elements

        for element in elements:
            if not element.content or not element.content.strip():
                continue

            # Base metadata from element
            element_metadata = {
                "source_element_id": element.element_id,
                "source_element_type": element.element_type,
                "page_number": element.page_number,
            }
            # Add bounding box if available
            if element.bbox:
                element_metadata["bbox"] = element.bbox
            # Add any additional element metadata
            if element.metadata:
                element_metadata.update(element.metadata)

            content = element.content

            # Handle different element types
            if element.element_type == "table":
                # Table content is already Markdown - chunk it normally
                pass
            elif element.element_type == "image":
                # Images: keep as single chunk (description or base64)
                # No chunking needed for image descriptions
                all_chunks.append(Chunk(
                    content=content,
                    chunk_id=f"{chunk_id_prefix}_{global_index}",
                    metadata=element_metadata,
                    start_char=0,
                    end_char=len(content),
                    token_count=self._estimate_tokens(content),
                ))
                global_index += 1
                continue

            # Chunk text/table content
            chunks = self.chunk_text(content, element_metadata, f"{chunk_id_prefix}_{global_index}")
            all_chunks.extend(chunks)
            global_index += len(chunks)

        return all_chunks

    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate token count using rough approximation.

        Rule of thumb: 1 token ≈ 4 characters for English text.
        This is used for context window budgeting.

        Args:
            text: Text to estimate tokens for

        Returns:
            Estimated token count
        """
        return len(text) // 4

    def merge_small_chunks(self, chunks: List[Chunk], min_size: Optional[int] = None) -> List[Chunk]:
        """
        Merge chunks that are too small with adjacent chunks.

        This post-processing step prevents tiny fragments that are
        too small for meaningful retrieval. It merges undersized
        chunks with their next neighbor.

        Args:
            chunks: List of chunks to process
            min_size: Minimum token count (default from config)

        Returns:
            List of chunks with small ones merged
        """
        min_size = min_size or self.min_chunk_size
        if len(chunks) <= 1:
            return chunks

        merged = []
        i = 0
        while i < len(chunks):
            current = chunks[i]
            # Keep if large enough or last chunk
            if current.token_count >= min_size or i == len(chunks) - 1:
                merged.append(current)
                i += 1
            else:
                # Merge with next chunk
                if i + 1 < len(chunks):
                    next_chunk = chunks[i + 1]
                    merged_content = current.content + "\n\n" + next_chunk.content
                    merged_metadata = current.metadata.copy()
                    merged_metadata["merged_from"] = [current.chunk_id, next_chunk.chunk_id]

                    merged.append(Chunk(
                        content=merged_content,
                        chunk_id=current.chunk_id,
                        metadata=merged_metadata,
                        start_char=current.start_char,
                        end_char=next_chunk.end_char,
                        token_count=self._estimate_tokens(merged_content),
                    ))
                    i += 2
                else:
                    merged.append(current)
                    i += 1

        return merged


def create_chunker(**kwargs) -> TextChunker:
    """
    Factory function to create TextChunker instance.

    Allows dependency injection and easier testing.

    Args:
        **kwargs: Arguments passed to TextChunker constructor

    Returns:
        TextChunker instance
    """
    return TextChunker(**kwargs)