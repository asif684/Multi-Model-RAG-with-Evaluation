"""
Main Ingestion Pipeline
=======================

This module orchestrates the complete multi-modal PDF ingestion process.
It combines PDF parsing, table extraction, image description, and text chunking
into a single unified pipeline.

Pipeline Stages:
1. Parse PDF → Extract text, tables, images (PDFParser)
2. Process Tables → Convert to Markdown + chunk
3. Process Images → Generate descriptions via Vision LLM
4. Chunk Text → Split with overlap using RecursiveCharacterTextSplitter
5. Generate Embeddings → Sentence-transformers (done externally)
6. Store in Vector DB → Qdrant (done externally)

Key Features:
- Modular design: each component is swappable
- Progress reporting with tqdm
- Error handling with graceful degradation
- Multi-modal support (text, tables, images)
- Configurable via config.yaml

Dependencies:
- PDFParser: Unstructured.io PDF parsing
- TableExtractor: HTML→Markdown conversion
- ImageDescriber: Groq Vision LLM
- TextChunker: Recursive chunking with overlap
- config: Configuration management

Usage:
    from ingestion import IngestionPipeline, ingest_pdf

    # Full pipeline with all features
    pipeline = IngestionPipeline(describe_images=True)
    doc = pipeline.ingest("document.pdf")

    # Quick one-shot ingestion
    doc = ingest_pdf("document.pdf")
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from tqdm import tqdm

from .pdf_parser import PDFParser, ParsedElement, parse_pdf
from .table_extractor import extract_table_from_element, table_to_context_string, TableData
from .image_describer import ImageDescriber, ImageDescription
from .chunker import TextChunker, Chunk, create_chunker

from config import config


@dataclass
class IngestedDocument:
    """
    Complete ingested document with all modalities.

    This is the output of the ingestion pipeline, containing all
    chunks separated by modality for targeted retrieval.

    Attributes:
        source_path: Path to the source PDF file
        document_id: Unique identifier for this document
        text_chunks: List of text chunks (including chunked tables)
        table_chunks: List of table chunks (Markdown format)
        image_chunks: List of image chunks (descriptions)
        metadata: Document-level metadata (counts, stats)
    """
    source_path: str
    document_id: str
    text_chunks: List[Chunk] = field(default_factory=list)
    table_chunks: List[Chunk] = field(default_factory=list)
    image_chunks: List[Chunk] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def all_chunks(self) -> List[Chunk]:
        """Get all chunks across all modalities."""
        return self.text_chunks + self.table_chunks + self.image_chunks

    @property
    def total_chunks(self) -> int:
        """Total number of chunks across all modalities."""
        return len(self.all_chunks)


class IngestionPipeline:
    """
    Complete ingestion pipeline for multi-modal PDF processing.

    This class coordinates all ingestion components into a single
    unified workflow. It handles:
    1. PDF parsing (text, tables, images)
    2. Table processing (Markdown conversion)
    3. Image description (Vision LLM)
    4. Text chunking (with overlap)

    The pipeline is designed to be modular - each component can be
    replaced or configured independently.

    Example:
        pipeline = IngestionPipeline(
            describe_images=True,
            extract_tables=True
        )
        doc = pipeline.ingest("document.pdf")
        # doc contains text_chunks, table_chunks, image_chunks
    """

    def __init__(
        self,
        pdf_parser: Optional[PDFParser] = None,
        table_extractor=None,  # Module functions (not used directly)
        image_describer: Optional[ImageDescriber] = None,
        chunker: Optional[TextChunker] = None,
        describe_images: bool = True,
        extract_tables: bool = True,
    ):
        """
        Initialize ingestion pipeline with components.

        Args:
            pdf_parser: Custom PDFParser instance (None = create from config)
            table_extractor: Table extractor module (unused, kept for API)
            image_describer: Custom ImageDescriber instance
            chunker: Custom TextChunker instance
            describe_images: Whether to generate image descriptions (needs Groq API)
            extract_tables: Whether to process tables
        """
        # Initialize PDF parser with config defaults
        # Note: extract_images=False to avoid PIL issues in some environments
        self.pdf_parser = pdf_parser or PDFParser(
            strategy=config.get("ingestion", "strategy", "fast"),
            extract_images=False,  # Disable to avoid PIL issues
            extract_tables=config.get("ingestion", "extract_tables", True),
            table_as_markdown=config.get("ingestion", "table_as_markdown", True),
        )
        self.table_extractor = table_extractor
        self.image_describer = image_describer
        self.chunker = chunker or create_chunker()
        self.describe_images = describe_images
        self.extract_tables = extract_tables

        # Initialize image describer lazily if needed
        if self.describe_images and self.image_describer is None:
            try:
                self.image_describer = ImageDescriber()
            except ValueError as e:
                print(f"Warning: Could not initialize ImageDescriber: {e}")
                self.describe_images = False

    def ingest(self, pdf_path: str, document_id: Optional[str] = None) -> IngestedDocument:
        """
        Ingest a PDF document completely through all pipeline stages.

        This is the main entry point. It executes the full pipeline:
        1. Parse PDF into elements (text, tables, images)
        2. Process tables → Markdown chunks
        3. Process images → Vision LLM descriptions
        4. Chunk text elements with overlap
        5. Return unified IngestedDocument

        Args:
            pdf_path: Path to PDF file
            document_id: Optional document identifier (defaults to filename)

        Returns:
            IngestedDocument with all modality chunks
        """
        if document_id is None:
            document_id = Path(pdf_path).stem

        print(f"[1/5] Parsing PDF: {pdf_path}")
        elements = self.pdf_parser.parse(pdf_path)
        print(f"       Found {len(elements)} elements")

        # Separate elements by modality
        text_elements = self.pdf_parser.get_text_elements(elements)
        table_elements = self.pdf_parser.get_table_elements(elements)
        image_elements = self.pdf_parser.get_image_elements(elements)

        print(f"       Text: {len(text_elements)}, Tables: {len(table_elements)}, Images: {len(image_elements)}")

        # Stage 2: Process tables → Markdown chunks
        print(f"[2/5] Processing {len(table_elements)} tables...")
        table_chunks = self._process_tables(table_elements, document_id)

        # Stage 3: Process images → Vision LLM descriptions
        print(f"[3/5] Processing {len(image_elements)} images...")
        image_chunks = self._process_images(image_elements, document_id)

        # Stage 4: Chunk text elements with overlap
        print(f"[4/5] Chunking {len(text_elements)} text elements...")
        text_chunks = self.chunker.chunk_elements(text_elements, f"{document_id}_text")

        # Stage 5: Tables already processed as chunks in stage 2
        if table_chunks:
            print(f"       Chunking table markdown...")
            # Tables are already in chunk format from _process_tables
            pass

        # Assemble final document
        doc = IngestedDocument(
            source_path=pdf_path,
            document_id=document_id,
            text_chunks=text_chunks,
            table_chunks=table_chunks,
            image_chunks=image_chunks,
            metadata={
                "total_elements": len(elements),
                "text_elements": len(text_elements),
                "table_elements": len(table_elements),
                "image_elements": len(image_elements),
                "total_chunks": len(text_chunks) + len(table_chunks) + len(image_chunks),
            }
        )

        print(f"[5/5] Ingestion complete: {doc.total_chunks} total chunks")
        return doc

    def _process_tables(self, table_elements: List[ParsedElement], document_id: str) -> List[Chunk]:
        """
        Process table elements into Markdown chunks.

        Each table is converted to Markdown (via TableExtractor) and
        wrapped in a Chunk with metadata (headers, row count, page).

        Args:
            table_elements: List of table ParsedElement objects
            document_id: Document identifier for chunk IDs

        Returns:
            List of Chunk objects (one per table)
        """
        if not self.extract_tables or not table_elements:
            return []

        chunks = []
        for i, element in enumerate(tqdm(table_elements, desc="Tables")):
            try:
                # Extract table data (headers, rows, Markdown)
                table_data = extract_table_from_element(element, table_as_markdown=True)

                # Create chunk with Markdown table
                chunk = Chunk(
                    content=table_data.markdown or table_to_context_string(table_data),
                    chunk_id=f"{document_id}_table_{i}",
                    metadata={
                        "element_type": "table",
                        "source_element_id": element.element_id,
                        "page_number": element.page_number,
                        "headers": table_data.headers,
                        "row_count": len(table_data.rows),
                        "bbox": element.bbox,
                    },
                    start_char=0,
                    end_char=len(table_data.markdown),
                    token_count=len(table_data.markdown) // 4,
                )
                chunks.append(chunk)

            except Exception as e:
                print(f"       Warning: Failed to process table {i}: {e}")

        return chunks

    def _process_images(self, image_elements: List[ParsedElement], document_id: str) -> List[Chunk]:
        """
        Process image elements into description chunks.

        If describe_images is True and ImageDescriber is available,
        generates descriptions using Groq Vision LLM. Otherwise,
        returns placeholder chunks.

        Args:
            image_elements: List of image ParsedElement objects
            document_id: Document identifier for chunk IDs

        Returns:
            List of Chunk objects (descriptions or placeholders)
        """
        # Fast path: no description generation
        if not self.describe_images or not image_elements or not self.image_describer:
            chunks = []
            for i, element in enumerate(image_elements):
                chunks.append(Chunk(
                    content="[Image - no description generated]",
                    chunk_id=f"{document_id}_image_{i}",
                    metadata={
                        "element_type": "image",
                        "source_element_id": element.element_id,
                        "page_number": element.page_number,
                        "has_description": False,
                        "bbox": element.bbox,
                    },
                    start_char=0,
                    end_char=0,
                    token_count=0,
                ))
            return chunks

        # Generate descriptions using Vision LLM
        chunks = []
        for i, element in enumerate(tqdm(image_elements, desc="Images")):
            try:
                # Get base64 image from metadata (set by PDFParser)
                image_base64 = element.metadata.get("image_base64", "")

                if not image_base64:
                    # No image data available
                    chunks.append(Chunk(
                        content="[Image - no image data available]",
                        chunk_id=f"{document_id}_image_{i}",
                        metadata={
                            "element_type": "image",
                            "source_element_id": element.element_id,
                            "page_number": element.page_number,
                            "has_description": False,
                            "bbox": element.bbox,
                        },
                        start_char=0,
                        end_char=0,
                        token_count=0,
                    ))
                    continue

                # Generate description using Vision LLM
                description = self.image_describer.describe_image(image_base64)

                chunk = Chunk(
                    content=description.description,
                    chunk_id=f"{document_id}_image_{i}",
                    metadata={
                        "element_type": "image",
                        "source_element_id": element.element_id,
                        "page_number": element.page_number,
                        "has_description": True,
                        "description_confidence": description.confidence,
                        "bbox": element.bbox,
                    },
                    start_char=0,
                    end_char=len(description.description),
                    token_count=len(description.description) // 4,
                )
                chunks.append(chunk)

            except Exception as e:
                print(f"       Warning: Failed to process image {i}: {e}")
                chunks.append(Chunk(
                    content=f"[Image - error: {str(e)}]",
                    chunk_id=f"{document_id}_image_{i}",
                    metadata={
                        "element_type": "image",
                        "source_element_id": element.element_id,
                        "page_number": element.page_number,
                        "has_description": False,
                        "error": str(e),
                        "bbox": element.bbox,
                    },
                    start_char=0,
                    end_char=0,
                    token_count=0,
                ))

        return chunks


def ingest_pdf(pdf_path: str, describe_images: bool = True, **kwargs) -> IngestedDocument:
    """
    Convenience function for one-shot PDF ingestion.

    Creates a pipeline with safe defaults (fast strategy, no images)
    and runs the full ingestion. Use this for quick processing.

    Args:
        pdf_path: Path to PDF file
        describe_images: Whether to generate image descriptions
        **kwargs: Additional arguments passed to IngestionPipeline

    Returns:
        IngestedDocument with all chunks
    """
    # Use safe defaults to avoid layout inference issues
    kwargs.setdefault("pdf_parser", PDFParser(
        strategy="fast",
        extract_images=False,  # Disable image extraction to avoid PIL issues
        extract_tables=True,
        table_as_markdown=True,
    ))
    pipeline = IngestionPipeline(describe_images=describe_images, **kwargs)
    return pipeline.ingest(pdf_path)