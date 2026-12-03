"""
Command-Line Interface for Multi-Model RAG System
==================================================

This module provides the main CLI entry point using Click framework.
It offers commands for ingestion, querying, evaluation, and system management.

Commands:
    init       - Initialize system (check config, create directories)
    ingest     - Ingest a PDF document into the RAG system
    query      - Query the RAG system with natural language
    evaluate   - Evaluate RAG quality using ground truth
    stats      - Show vector store statistics
    serve      - Start FastAPI REST server

Features:
- Rich console output with tables, progress bars, markdown
- Progress indicators for long-running operations
- Streaming and non-streaming query modes
- Modality filtering (text, table, image)
- Cross-encoder reranking toggle
- Output file saving

Dependencies:
- click: CLI framework
- rich: Rich console output
- uvicorn: ASGI server for API mode

Usage:
    python -m src.cli.main init
    python -m src.cli.main ingest data/raw/paper.pdf
    python -m src.cli.main query "What is attention?"
    python -m src.cli.main evaluate data/eval/ground_truth.json
    python -m src.cli.main serve
"""

import sys
import os
import json
from pathlib import Path
from typing import Optional, List
import click
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich.markdown import Markdown

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline import create_rag_pipeline
from evaluation import CustomRAGEvaluator
from config import config


console = Console()


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """Multi-Model RAG System - Query documents with text, tables, and images."""
    pass


@cli.command()
@click.argument("pdf_path", type=click.Path(exists=True))
@click.option("--doc-id", "-i", help="Document ID (defaults to filename)")
@click.option("--no-images", is_flag=True, help="Skip image description (faster)")
@click.option("--no-tables", is_flag=True, help="Skip table extraction")
def ingest(pdf_path: str, doc_id: Optional[str], no_images: bool, no_tables: bool):
    """
    Ingest a PDF document into the RAG system.

    This command:
    1. Parses PDF with Unstructured.io (text, tables, images)
    2. Chunks content with overlap
    3. Generates embeddings (BGE-small)
    4. Stores in Qdrant by modality

    Args:
        pdf_path: Path to PDF file
        doc_id: Custom document ID (default: filename)
        no_images: Skip image description generation
        no_tables: Skip table extraction
    """
    from ingestion import IngestionPipeline
    from embeddings import create_embedder
    from vector_store import create_vector_store
    import numpy as np

    doc_id = doc_id or Path(pdf_path).stem

    console.print(f"[bold blue]Ingesting document:[/bold blue] {pdf_path}")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        # Initialize pipeline
        task = progress.add_task("Initializing pipeline...", total=None)

        pipeline = IngestionPipeline(
            describe_images=not no_images,
            extract_tables=not no_tables,
        )
        embedder = create_embedder()
        vector_store = create_vector_store()

        progress.update(task, description="Parsing PDF...")
        doc = pipeline.ingest(pdf_path, doc_id)

        progress.update(task, description="Generating embeddings and storing...")
        all_chunks = doc.all_chunks

        # Process in batches for memory efficiency
        batch_size = 50
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i:i+batch_size]
            texts = [c.content for c in batch]
            metadatas = [c.metadata for c in batch]

            result = embedder.embed_texts(texts, metadatas, show_progress=False)

            # Upsert to Qdrant by modality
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

    # Show ingestion summary
    stats = vector_store.get_all_collections_info()

    table = Table(title="Ingestion Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Document ID", doc_id)
    table.add_row("Total Chunks", str(doc.total_chunks))
    table.add_row("Text Chunks", str(len(doc.text_chunks)))
    table.add_row("Table Chunks", str(len(doc.table_chunks)))
    table.add_row("Image Chunks", str(len(doc.image_chunks)))

    console.print(table)

    console.print("\n[bold]Vector Store Stats:[/bold]")
    for name, stat in stats.items():
        console.print(f"  {name}: {stat['points_count']} points")


@cli.command()
@click.argument("query", type=str)
@click.option("--top-k", "-k", default=5, help="Number of results to retrieve")
@click.option("--modality", "-m", multiple=True, help="Filter by modality (text, table, image)")
@click.option("--no-rerank", is_flag=True, help="Disable cross-encoder reranking")
@click.option("--stream", "-s", is_flag=True, help="Stream the answer")
@click.option("--output", "-o", type=click.Path(), help="Save answer to file")
def query(query: str, top_k: int, modality: List[str], no_rerank: bool, stream: bool, output: Optional[str]):
    """
    Query the RAG system with natural language.

    Pipeline:
    1. Multi-modal retrieval with RRF fusion
    2. Optional cross-encoder reranking
    3. Answer generation with citations

    Args:
        query: Natural language question
        top_k: Number of results to retrieve
        modality: Filter modalities (text, table, image)
        no_rerank: Disable cross-encoder reranking
        stream: Stream answer token-by-token
        output: Save answer to file
    """
    from pipeline import create_rag_pipeline
    from generation.generator import GroqGenerator

    console.print(f"[bold blue]Query:[/bold blue] {query}")

    # Check for Groq API key
    api_key = config.groq_api_key
    if not api_key or api_key == "your_groq_api_key_here":
        console.print("[red]Error: GROQ_API_KEY not set. Please add it to your .env file.[/red]")
        console.print("Get a free key at: https://console.groq.com/keys")
        sys.exit(1)

    # Initialize RAG pipeline
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Initializing RAG pipeline...", total=None)
        rag = create_rag_pipeline()

    # Execute query
    modalities = list(modality) if modality else None

    if stream:
        # Streaming mode: print chunks as they arrive
        console.print("\n[bold]Answer:[/bold]")
        answer = ""
        for chunk in rag.query_stream(
            query=query,
            top_k=top_k,
            modalities=modalities,
            use_reranker=not no_rerank,
        ):
            console.print(chunk, end="")
            answer += chunk
        console.print()
    else:
        # Non-streaming with progress indicator
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Generating answer...", total=None)
            result = rag.query(
                query=query,
                top_k=top_k,
                modalities=modalities,
                use_reranker=not no_rerank,
            )

        # Display formatted answer with markdown
        console.print("\n[bold]Answer:[/bold]")
        console.print(Markdown(result.answer))

        # Display citations table
        if result.citations:
            console.print("\n[bold]Citations:[/bold]")
            cite_table = Table()
            cite_table.add_column("ID", style="cyan")
            cite_table.add_column("Modality", style="green")
            cite_table.add_column("Page", style="yellow")
            cite_table.add_column("Score", style="magenta")
            cite_table.add_column("Preview", style="white")

            for cite in result.citations:
                cite_table.add_row(
                    str(cite["id"]),
                    cite["modality"],
                    str(cite["page"]),
                    f"{cite['score']:.4f}",
                    cite["content_preview"][:80] + "..." if len(cite["content_preview"]) > 80 else cite["content_preview"]
                )
            console.print(cite_table)

        # Display metadata
        console.print(f"\n[dim]Retrieved {result.metadata.get('num_retrieved', 0)} documents | "
                      f"Modalities: {', '.join(result.metadata.get('modalities', []))} | "
                      f"Reranker: {'Yes' if result.metadata.get('reranker_used') else 'No'}[/dim]")

        answer = result.answer

    # Save to file if requested
    if output:
        with open(output, 'w') as f:
            f.write(answer)
        console.print(f"\n[green]Answer saved to {output}[/green]")


@cli.command()
@click.argument("ground_truth_file", type=click.Path(exists=True))
@click.option("--questions", "-q", type=click.Path(exists=True), help="Optional file with test questions")
@click.option("--output", "-o", type=click.Path(), help="Save evaluation results")
def evaluate(ground_truth_file: str, questions: Optional[str], output: Optional[str]):
    """
    Evaluate the RAG system using ground truth Q&A pairs.

    Runs the full RAG pipeline on test questions and computes RAGAS metrics:
    - Faithfulness
    - Answer Relevancy
    - Context Precision
    - Context Recall
    - Context Relevancy

    Args:
        ground_truth_file: JSON file with question/ground_truth pairs
        questions: Optional separate questions file
        output: Save results to file
    """
    from pipeline import create_rag_pipeline
    from evaluation import CustomRAGEvaluator, EvaluationSample

    console.print(f"[bold blue]Loading ground truth from:[/bold blue] {ground_truth_file}")

    with open(ground_truth_file, 'r') as f:
        ground_truths = json.load(f)

    # Extract questions and ground truths
    test_questions = [item["question"] for item in ground_truths]
    gt_answers = [item["ground_truth"] for item in ground_truths]

    console.print(f"[bold]Evaluating on {len(test_questions)} questions...[/bold]")

    # Initialize pipeline
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Initializing RAG pipeline...", total=None)
        rag = create_rag_pipeline()

    # Run evaluation
    evaluator = CustomRAGEvaluator()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Running evaluation...", total=None)
        result = evaluator.evaluate_rag_pipeline(rag, test_questions, gt_answers)

    # Display results
    evaluator.print_summary(result)

    # Save results
    if output:
        evaluator.save_results(result, output)
        console.print(f"\n[green]Results saved to {output}[/green]")


@cli.command()
def stats():
    """Show vector store statistics."""
    from vector_store import create_vector_store

    vector_store = create_vector_store()
    info = vector_store.get_all_collections_info()

    table = Table(title="Vector Store Statistics")
    table.add_column("Collection", style="cyan")
    table.add_column("Points", style="green")
    table.add_column("Vectors", style="yellow")
    table.add_column("Status", style="magenta")

    for name, stat in info.items():
        table.add_row(
            name,
            str(stat['points_count']),
            str(stat.get('vectors_count', 'N/A')),
            stat['status']
        )

    console.print(table)


@cli.command()
@click.option("--host", default="0.0.0.0", help="Host to bind to")
@click.option("--port", default=8000, help="Port to bind to")
def serve(host: str, port: int):
    """Start the FastAPI REST server."""
    console.print(f"[bold blue]Starting server on {host}:{port}[/bold blue]")
    console.print("[dim]Press Ctrl+C to stop[/dim]")

    import uvicorn
    from api.server import app

    uvicorn.run(app, host=host, port=port)


@cli.command()
def init():
    """Initialize the system (create directories, check config)."""
    from vector_store import create_vector_store

    console.print("[bold blue]Initializing Multi-Model RAG System...[/bold blue]")

    # Check config
    console.print("\n[bold]Configuration:[/bold]")
    console.print(f"  Embedding model: {config.embedding_model}")
    console.print(f"  LLM model: {config.llm_model}")
    console.print(f"  Qdrant: {config.qdrant_host}:{config.qdrant_port}")
    console.print(f"  Retrieval top_k: {config.get('retrieval', 'top_k')}")
    console.print(f"  Rerank top_k: {config.get('retrieval', 'rerank_top_k')}")

    # Check API key
    api_key = config.groq_api_key
    if api_key and api_key != "your_groq_api_key_here":
        console.print("  [green][OK] Groq API key configured[/green]")
    else:
        console.print("  [yellow][WARN] Groq API key not set (required for generation)[/yellow]")
        console.print("    Get free key at: https://console.groq.com/keys")

    # Initialize vector store
    console.print("\n[bold]Initializing vector store...[/bold]")
    vector_store = create_vector_store()
    stats = vector_store.get_all_collections_info()

    console.print("\n[bold]Vector Store Collections:[/bold]")
    for name, stat in stats.items():
        console.print(f"  {name}: {stat['points_count']} points ({stat['status']})")

    # Create data directories
    data_dir = Path(__file__).parent.parent.parent / "data"
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)
    (data_dir / "eval").mkdir(parents=True, exist_ok=True)

    console.print("\n[green][OK] Initialization complete![/green]")
    console.print("\nNext steps:")
    console.print("  1. Add PDF documents to data/raw/")
    console.print("  2. Run: python -m src.cli.main ingest data/raw/your_document.pdf")
    console.print("  3. Run: python -m src.cli.main query \"Your question here\"")


if __name__ == "__main__":
    cli()