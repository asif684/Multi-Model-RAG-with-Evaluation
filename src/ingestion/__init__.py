"""
Ingestion module for multi-modal PDF processing.

This module provides the complete ingestion pipeline for extracting
text, tables, and images from PDF documents.

Components:
- PDFParser: Unstructured.io wrapper for PDF parsing
- TableExtractor: HTML to Markdown table conversion
- ImageDescriber: Groq Vision LLM image descriptions
- TextChunker: Recursive text chunking with overlap
- IngestionPipeline: End-to-end orchestration

Usage:
    from ingestion import IngestionPipeline, ingest_pdf

    # Full pipeline
    pipeline = IngestionPipeline()
    doc = pipeline.ingest("document.pdf")

    # Quick one-shot
    doc = ingest_pdf("document.pdf")
"""

from .pdf_parser import PDFParser, ParsedElement, parse_pdf
from .table_extractor import extract_table_from_element, table_to_context_string, TableData
from .image_describer import ImageDescriber, ImageDescription, create_image_describer
from .chunker import TextChunker, Chunk, create_chunker
from .pipeline import IngestionPipeline, IngestedDocument, ingest_pdf

__all__ = [
    "PDFParser",
    "ParsedElement",
    "parse_pdf",
    "extract_table_from_element",
    "table_to_context_string",
    "TableData",
    "ImageDescriber",
    "ImageDescription",
    "create_image_describer",
    "TextChunker",
    "Chunk",
    "create_chunker",
    "IngestionPipeline",
    "IngestedDocument",
    "ingest_pdf",
]