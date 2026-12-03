# Multi-Model RAG with Evaluation

A complete multi-modal RAG (Retrieval-Augmented Generation) system that handles text, tables, and images from PDF documents. Built with free LLMs (Groq API), local embeddings, Qdrant vector database, and custom RAGAS evaluation.

## Features

- **Multi-modal PDF Processing**: Extract text, tables (as Markdown), and images from PDFs
- **Vision LLM Image Description**: Uses Groq's Llama 3.2 Vision to describe images
- **Vector Search**: Qdrant vector database with cosine similarity
- **Cross-Encoder Reranking**: Improves retrieval relevance
- **Free LLM Generation**: Groq API (Llama 3.1 70B) for answer generation with citations
- **Custom RAGAS Evaluation**: Faithfulness, Answer Relevancy, Context Precision/Recall/Relevancy
- **CLI & API**: Full command-line interface and FastAPI server

## Architecture

```
PDF Document
    │
    ▼
┌─────────────────────────────────────┐
│  Document Ingestion Pipeline        │
│  (Unstructured.io + Vision LLM)     │
│  - Text chunks                      │
│  - Table extraction (markdown)      │
│  - Image descriptions (via LLM)     │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Embedding Generation               │
│  (BAAI/bge-small-en-v1.5, 384-dim)  │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Qdrant Vector Database             │
│  - Separate collections per modality│
│  - Metadata: page, type, source     │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Retrieval + Reranking              │
│  - Multi-modal search (RRF fusion)  │
│  - Cross-encoder reranking          │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Answer Generation (Groq LLM)       │
│  - Context-aware with citations     │
│  - Streaming support                │
└─────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────┐
│  Custom RAGAS Evaluation            │
│  - Faithfulness, Relevancy          │
│  - Context Precision/Recall         │
└─────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10+
- Groq API key (free at https://console.groq.com/keys)

### Installation

```bash
# Clone and setup
cd Multi-Model-RAG-with-Evaluation
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### Initialize

```bash
python -m src.cli.main init
```

### Ingest a PDF

```bash
python -m src.cli.main ingest data/raw/your_document.pdf
```

### Query

```bash
python -m src.cli.main query "What is the attention mechanism?"
```

### Evaluate

```bash
python -m src.cli.main evaluate data/eval/ground_truth.json
```

### Start API Server

```bash
python -m src.cli.main serve
# Or directly: uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```

## Configuration

Edit `config.yaml` to customize:
- Embedding model
- LLM model (Groq)
- Retrieval parameters (top_k, rerank_top_k)
- Chunking strategy
- Qdrant settings

## Project Structure

```
Multi-Model-RAG-with-Evaluation/
├── config.yaml                 # Configuration
├── requirements.txt            # Dependencies
├── docker-compose.yml          # Qdrant + UI
├── .env.example               # Environment template
├── data/
│   ├── raw/                   # Source PDFs
│   └── eval/                  # Ground truth for evaluation
├── src/
│   ├── config.py              # Configuration management
│   ├── ingestion/             # PDF parsing, tables, images
│   ├── embeddings/            # Sentence-transformers wrapper
│   ├── vector_store/          # Qdrant client
│   ├── retrieval/             # Multi-modal search + reranking
│   ├── generation/            # Groq LLM answer generation
│   ├── pipeline/              # End-to-end RAG pipeline
│   ├── evaluation/            # Custom RAGAS metrics
│   ├── cli/                   # Command-line interface
│   └── api/                   # FastAPI server
├── tests/
│   ├── test_step*.py          # Step-by-step verification
│   └── test_step11_cli.py     # CLI/API tests
└── README.md
```

## API Endpoints

- `GET /health` - Health check
- `POST /query` - Query the RAG system
- `POST /ingest` - Ingest a PDF (background task)
- `POST /evaluate` - Evaluate with ground truth
- `GET /stats` - Vector store statistics
- `GET /config` - Current configuration

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Faithfulness | Answer consistency with retrieved contexts |
| Answer Relevancy | Answer relevance to the question |
| Context Precision | Precision of relevant contexts at each rank |
| Context Recall | Coverage of ground truth by contexts |
| Context Relevancy | Relevance of contexts to the question |

## Testing

Run step-by-step verification:

```bash
python tests/test_step1_env.py      # Environment setup
python tests/test_step2_pdf.py      # PDF verification
python tests/test_step3_ingestion.py # Ingestion pipeline
python tests/test_step4_embeddings.py # Embeddings
python tests/test_step5_qdrant.py   # Vector store
python tests/test_step6_retrieval.py # Retrieval + reranking
python tests/test_step7_generation.py # LLM generation
python tests/test_step8_pipeline.py  # End-to-end pipeline
python tests/test_step9_evaluation.py # Evaluation
python tests/test_step10_e2e.py     # Full integration
python tests/test_step11_cli.py     # CLI/API
```

## License

MIT License