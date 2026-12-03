"""
PDF Parser Module
=================

This module handles PDF document parsing using the Unstructured.io library.
It extracts text, tables, and images from PDFs and converts them into a
unified structured format for downstream processing.

Key Features:
- Multi-modal extraction: text, tables, images
- Configurable parsing strategies (fast, hi_res, ocr_only)
- Table extraction as HTML/Markdown
- Image extraction as base64 for vision LLM processing
- Bounding box extraction for spatial awareness
- Page number preservation for citations

Dependencies:
- unstructured: PDF parsing and element extraction
- Pillow: Image processing
- base64: Image encoding for vision LLM

Usage:
    from ingestion import parse_pdf, PDFParser

    # Simple usage
    elements = parse_pdf("document.pdf")

    # Or with custom settings
    parser = PDFParser(strategy="hi_res", extract_images=True)
    elements = parser.parse("document.pdf")
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import (
    Element, Text, Table, Image, Title, NarrativeText, ListItem
)
import base64
from PIL import Image as PILImage
import io


@dataclass
class ParsedElement:
    """
    Represents a single parsed element from a PDF document.

    This is the unified internal representation for all extracted content
    regardless of source modality (text, table, image).

    Attributes:
        element_type: Type of element - "text", "table", or "image"
        content: Main content - plain text, markdown table, or base64 image
        metadata: Additional metadata (category, parent_id, HTML for tables, etc.)
        page_number: Source page number (1-indexed) for citations
        element_id: Unique identifier for this element
        bbox: Bounding box coordinates [x1, y1, x2, y2] if available
    """
    element_type: str  # text, table, image
    content: str       # text content, markdown table, or image base64
    metadata: Dict[str, Any] = field(default_factory=dict)
    page_number: int = 0
    element_id: str = ""
    bbox: Optional[List[float]] = None  # [x1, y1, x2, y2] coordinates


class PDFParser:
    """
    Parses PDF documents into structured elements using Unstructured.io.

    This class wraps the Unstructured.io partition_pdf function and converts
    its output into our unified ParsedElement format. It supports multiple
    parsing strategies optimized for different document types.

    Parsing Strategies:
    - "fast": Quick text extraction, no layout analysis
    - "hi_res": High-resolution layout analysis (slower, more accurate)
    - "ocr_only": OCR-only mode for scanned documents
    - "auto": Automatic strategy selection

    Example:
        parser = PDFParser(
            strategy="hi_res",
            extract_images=True,
            extract_tables=True,
            table_as_markdown=True
        )
        elements = parser.parse("document.pdf")
    """

    def __init__(
        self,
        strategy: str = "fast",
        extract_images: bool = True,
        extract_tables: bool = True,
        table_as_markdown: bool = True,
        languages: Optional[List[str]] = None,
    ):
        """
        Initialize PDF parser with configuration options.

        Args:
            strategy: Partition strategy - "auto", "fast", "hi_res", "ocr_only"
                     "fast" = quick text extraction
                     "hi_res" = high-res layout detection (best for complex layouts)
                     "ocr_only" = OCR mode for scanned PDFs
            extract_images: Whether to extract and encode images as base64
            extract_tables: Whether to extract tables with structure
            table_as_markdown: Convert table HTML to Markdown format
            languages: OCR languages list (e.g., ["eng", "fra"])
        """
        self.strategy = strategy
        self.extract_images = extract_images
        self.extract_tables = extract_tables
        self.table_as_markdown = table_as_markdown
        self.languages = languages or ["eng"]

    def parse(self, pdf_path: str) -> List[ParsedElement]:
        """
        Parse a PDF file and return structured elements.

        This is the main entry point. It uses Unstructured.io's partition_pdf
        to extract all elements, then converts them to our unified format.

        Args:
            pdf_path: Absolute or relative path to PDF file

        Returns:
            List of ParsedElement objects containing text, tables, and images

        Raises:
            FileNotFoundError: If PDF file doesn't exist
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        # Partition PDF using Unstructured.io
        # This is the core extraction call - it does the heavy lifting
        elements = partition_pdf(
            filename=pdf_path,
            strategy=self.strategy,                    # Parsing strategy
            extract_images_in_pdf=self.extract_images,  # Extract images
            infer_table_structure=self.extract_tables,  # Table structure detection
            # Extract both images and tables as image blocks
            extract_image_block_types=["Image", "Table"] if self.extract_images else None,
            image_output_dir_path=None,  # Keep in memory, don't save to disk
            languages=self.languages,    # OCR languages
        )

        # Convert Unstructured elements to our ParsedElement format
        parsed_elements = []
        for i, element in enumerate(elements):
            parsed = self._convert_element(element, i)
            if parsed:
                parsed_elements.append(parsed)

        return parsed_elements

    def _convert_element(self, element: Element, index: int) -> Optional[ParsedElement]:
        """
        Convert an Unstructured element to our ParsedElement format.

        This method handles the conversion of different element types
        (Text, Table, Image) into our unified format, preserving
        metadata like page numbers and bounding boxes.

        Args:
            element: Unstructured element from partition_pdf
            index: Element index for unique ID generation

        Returns:
            ParsedElement or None if element type not supported
        """
        element_type = type(element).__name__
        # Get page number from element metadata (1-indexed)
        page_number = getattr(element.metadata, 'page_number', 0)
        element_id = f"{element_type}_{index}_{page_number}"

        # Extract bounding box coordinates if available
        # Format: [x1, y1, x2, y2] in PDF coordinate space
        bbox = None
        if hasattr(element.metadata, 'coordinates') and element.metadata.coordinates:
            coords = element.metadata.coordinates.points
            if coords:
                x_coords = [p[0] for p in coords]
                y_coords = [p[1] for p in coords]
                bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]

        # Handle text elements (Text, NarrativeText, Title, ListItem)
        if isinstance(element, (Text, NarrativeText, Title, ListItem)):
            return ParsedElement(
                element_type="text",
                content=str(element),
                metadata={
                    "category": element_type,  # Original Unstructured type
                    "parent_id": getattr(element.metadata, 'parent_id', None),
                },
                page_number=page_number,
                element_id=element_id,
                bbox=bbox,
            )

        # Handle table elements
        elif isinstance(element, Table):
            content = str(element)
            # Convert to HTML/Markdown if available and requested
            if self.table_as_markdown and hasattr(element.metadata, 'text_as_html'):
                content = element.metadata.text_as_html

            return ParsedElement(
                element_type="table",
                content=content,
                metadata={
                    "category": "table",
                    "text_as_html": getattr(element.metadata, 'text_as_html', None),
                    "parent_id": getattr(element.metadata, 'parent_id', None),
                },
                page_number=page_number,
                element_id=element_id,
                bbox=bbox,
            )

        # Handle image elements
        elif isinstance(element, Image):
            # Extract image as base64 for vision LLM processing
            image_base64 = None
            if hasattr(element.metadata, 'image_base64') and element.metadata.image_base64:
                image_base64 = element.metadata.image_base64
            elif hasattr(element.metadata, 'image_path') and element.metadata.image_path:
                # Fallback: load from file path if base64 not available
                try:
                    with open(element.metadata.image_path, "rb") as f:
                        image_base64 = base64.b64encode(f.read()).decode()
                except:
                    pass

            return ParsedElement(
                element_type="image",
                content=image_base64 or "",
                metadata={
                    "category": "image",
                    "image_base64": image_base64,  # For vision LLM
                    "parent_id": getattr(element.metadata, 'parent_id', None),
                },
                page_number=page_number,
                element_id=element_id,
                bbox=bbox,
            )

        # Unsupported element type
        return None

    def get_elements_by_type(self, elements: List[ParsedElement], element_type: str) -> List[ParsedElement]:
        """Filter elements by type (text, table, image)."""
        return [e for e in elements if e.element_type == element_type]

    def get_text_elements(self, elements: List[ParsedElement]) -> List[ParsedElement]:
        """Get all text elements."""
        return self.get_elements_by_type(elements, "text")

    def get_table_elements(self, elements: List[ParsedElement]) -> List[ParsedElement]:
        """Get all table elements."""
        return self.get_elements_by_type(elements, "table")

    def get_image_elements(self, elements: List[ParsedElement]) -> List[ParsedElement]:
        """Get all image elements."""
        return self.get_elements_by_type(elements, "image")


def parse_pdf(pdf_path: str, **kwargs) -> List[ParsedElement]:
    """
    Convenience function for one-shot PDF parsing.

    Args:
        pdf_path: Path to PDF file
        **kwargs: Arguments passed to PDFParser constructor

    Returns:
        List of ParsedElement objects
    """
    parser = PDFParser(**kwargs)
    return parser.parse(pdf_path)