"""
Table Extraction Module
=======================

This module handles extraction and conversion of tables from PDF documents.
It converts HTML tables (from Unstructured.io) into structured data and
Markdown format for better LLM comprehension.

Key Features:
- HTML table parsing using BeautifulSoup
- Header detection (thead or first row)
- Markdown table generation with proper formatting
- Row/column padding for irregular tables
- Context string generation for LLM embeddings
- Pipe escaping for Markdown compatibility

Dependencies:
- BeautifulSoup4: HTML parsing
- re: Regular expressions for cleaning

Usage:
    from ingestion import extract_table_from_element, table_to_context_string

    # Extract from Unstructured Table element
    table_data = extract_table_from_element(element)

    # Get Markdown for storage
    markdown = table_data.markdown

    # Get context string for embeddings
    context = table_to_context_string(table_data)
"""

import re
from typing import List, Optional
from dataclasses import dataclass
from bs4 import BeautifulSoup


@dataclass
class TableData:
    """
    Structured representation of a table.

    Attributes:
        headers: List of column header strings
        rows: List of rows, each row is a list of cell strings
        markdown: Markdown-formatted table string
        html: Original HTML table string
    """
    headers: List[str]
    rows: List[List[str]]
    markdown: str
    html: str


def html_table_to_markdown(html: str) -> str:
    """
    Convert an HTML table to Markdown format.

    This is a standalone function for simple HTML-to-Markdown conversion.
    It handles basic table structure with headers and data rows.

    Args:
        html: HTML string containing a <table> element

    Returns:
        Markdown-formatted table string, or empty string if no table found
    """
    soup = BeautifulSoup(html, 'html.parser')
    table = soup.find('table')
    if not table:
        return ""

    markdown_lines = []

    # Extract headers from thead or first row
    headers = []
    header_row = table.find('thead')
    if header_row:
        # Headers in thead section
        for th in header_row.find_all('th'):
            headers.append(th.get_text(strip=True))
    else:
        # Fallback: use first row as headers
        first_row = table.find('tr')
        if first_row:
            for th in first_row.find_all(['th', 'td']):
                headers.append(th.get_text(strip=True))

    # Write header row and separator
    if headers:
        markdown_lines.append("| " + " | ".join(headers) + " |")
        markdown_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    # Extract data rows from tbody or table
    tbody = table.find('tbody') or table
    rows = tbody.find_all('tr')

    # Determine where data rows start
    start_idx = 0 if not header_row else 0
    if header_row:
        start_idx = 1 if table.find('thead') else 1

    # Process each data row
    for row in rows[start_idx:]:
        cells = row.find_all(['td', 'th'])
        # Escape pipe characters in cell content
        cell_texts = [cell.get_text(strip=True).replace('|', '\\|') for cell in cells]
        # Pad cells to match header count
        while len(cell_texts) < len(headers):
            cell_texts.append("")
        markdown_lines.append("| " + " | ".join(cell_texts) + " |")

    return "\n".join(markdown_lines)


def extract_table_from_element(element, table_as_markdown: bool = True) -> TableData:
    """
    Extract structured table data from an Unstructured Table element.

    This is the main extraction function. It takes an Unstructured Table element
    (from partition_pdf) and converts it into structured TableData with headers,
    rows, Markdown, and HTML.

    Args:
        element: Unstructured Table element from partition_pdf
        table_as_markdown: Whether to generate Markdown output

    Returns:
        TableData object with headers, rows, markdown, and HTML
    """
    # Get HTML representation from Unstructured metadata
    html = getattr(element.metadata, 'text_as_html', '')

    if not html:
        # Fallback: parse text representation if no HTML available
        text = str(element)
        rows = [line.split('\t') for line in text.strip().split('\n') if line.strip()]
        if rows:
            headers = rows[0] if rows else []
            data_rows = rows[1:] if len(rows) > 1 else []
        else:
            headers = []
            data_rows = []
    else:
        # Parse HTML table structure
        soup = BeautifulSoup(html, 'html.parser')
        table = soup.find('table')

        if not table:
            headers = []
            data_rows = []
        else:
            # Extract headers from thead or first row
            headers = []
            thead = table.find('thead')
            if thead:
                for th in thead.find_all('th'):
                    headers.append(th.get_text(strip=True))
            else:
                first_row = table.find('tr')
                if first_row:
                    for th in first_row.find_all(['th', 'td']):
                        headers.append(th.get_text(strip=True))

            # Extract data rows
            data_rows = []
            tbody = table.find('tbody') or table
            for row in tbody.find_all('tr'):
                # Skip header rows if we already processed thead
                if thead and row in thead.find_all('tr'):
                    continue
                cells = row.find_all(['td', 'th'])
                cell_texts = [cell.get_text(strip=True) for cell in cells]
                if cell_texts:
                    data_rows.append(cell_texts)

    # Generate Markdown table if requested
    markdown = ""
    if table_as_markdown and (headers or data_rows):
        markdown_lines = []
        if headers:
            markdown_lines.append("| " + " | ".join(headers) + " |")
            markdown_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

        for row in data_rows:
            # Pad row to match header count
            padded_row = row + [""] * (len(headers) - len(row))
            # Escape pipe characters for valid Markdown
            cell_texts = [cell.replace('|', '\\|') for cell in padded_row[:len(headers)]]
            markdown_lines.append("| " + " | ".join(cell_texts) + " |")
        markdown = "\n".join(markdown_lines)

    return TableData(
        headers=headers,
        rows=data_rows,
        markdown=markdown,
        html=html,
    )


def clean_table_markdown(markdown: str) -> str:
    """
    Clean up Markdown table formatting.

    Removes extra whitespace and ensures proper pipe alignment.

    Args:
        markdown: Raw Markdown table string

    Returns:
        Cleaned Markdown string
    """
    if not markdown:
        return ""

    lines = markdown.split('\n')
    cleaned = []

    for line in lines:
        # Normalize whitespace
        line = re.sub(r'\s+', ' ', line.strip())
        # Keep only valid table rows (start and end with pipe)
        if line.startswith('|') and line.endswith('|'):
            cleaned.append(line)

    return '\n'.join(cleaned)


def table_to_context_string(table_data: TableData, max_rows: int = 20) -> str:
    """
    Convert table to a context string for embedding or LLM consumption.

    Creates a human-readable text representation of the table suitable for
    embedding models or direct LLM context. Includes headers and row data
    in a key-value format.

    Args:
        table_data: TableData object to convert
        max_rows: Maximum number of rows to include (prevents context overflow)

    Returns:
        Formatted string representation of the table
    """
    if not table_data.headers and not table_data.rows:
        return ""

    parts = []
    if table_data.headers:
        parts.append("Table Headers: " + ", ".join(table_data.headers))

    if table_data.rows:
        parts.append(f"Table Data ({min(len(table_data.rows), max_rows)} rows):")
        for i, row in enumerate(table_data.rows[:max_rows]):
            # Create key-value pairs from headers and row values
            row_str = " | ".join(f"{h}: {v}" for h, v in zip(table_data.headers, row) if v)
            if row_str:
                parts.append(f"  Row {i+1}: {row_str}")

        if len(table_data.rows) > max_rows:
            parts.append(f"  ... and {len(table_data.rows) - max_rows} more rows")

    return "\n".join(parts)