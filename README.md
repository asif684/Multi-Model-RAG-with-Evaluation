# Multi-Model RAG with Evaluation

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Build Status](https://img.shields.io/github/actions/workflow/status/asif684/Multi-Model-RAG-with-Evaluation/ci-cd.yml?branch=main&logo=github-actions)](https://github.com/asif684/Multi-Model-RAG-with-Evaluation/actions)
[![Coverage](https://img.shields.io/codecov/c/github/asif684/Multi-Model-RAG-with-Evaluation)](https://codecov.io/gh/asif684/Multi-Model-RAG-with-Evaluation)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Langfuse](https://img.shields.io/badge/Observability-Langfuse-orange)](https://langfuse.com)

> **A production-ready, multi-modal RAG system** that handles text, tables, and images from PDF documents. Built with free LLMs (Groq API), local embeddings, Qdrant vector database, custom RAGAS evaluation, and enterprise-grade Azure integration.

---

## 🎯 Quick Demo

```bash
# 1. Clone & setup (2 minutes)
git clone https://github.com/asif684/Multi-Model-RAG-with-Evaluation.git
cd Multi-Model-RAG-with-Evaluation
pip install -r requirements.txt
cp .env.example .env  # Add your GROQ_API_KEY

# 2. Initialize & ingest (30 seconds)
python -m src.cli.main init
python -m src.cli.main ingest data/raw/your_document.pdf

# 3. Query with citations
python -m src.cli.main query "What is the attention mechanism?"
```

---

## ✨ Features at a Glance

| Category | Features |
|----------|----------|
| **📄 Multi-modal Ingestion** | Text, Tables (Markdown), Images (Vision LLM descriptions) |
| **🔍 Retrieval** | Multi-modal RRF fusion + Cross-encoder reranking (ms-marco-MiniLM-L-6-v2) |
| **🧠 Generation** | Groq Llama 3.1 70B with citations `[text:1]`, `[table:2]`, `[image:3]` |
| **📊 Evaluation** | Custom RAGAS: Faithfulness, Relevancy, Context Precision/Recall/Relevancy |
| **🔐 Enterprise Auth** | Microsoft Entra ID (Client Credentials, Auth Code, Device Code, Managed Identity) |
| **🛡️ Azure RBAC** | Role assignments, custom roles, ABAC conditions, PIM integration |
| **📦 Container Registry** | ACR build/push/scan, geo-replication, webhooks, CMK encryption |
| **☁️ VM/VMSS Deploy** | Auto-scaling VMSS, VNet/NSG/LoadBalancer, extensions, spot instances |
| **🔍 Observability** | Langfuse tracing, cost/latency tracking, feedback, prompt versioning |
| **📊 Evaluation** | Faithfulness, Relevancy, Context Precision/Recall/Relevancy |
| **🚀 CI/CD** | GitHub Actions: lint → test → security scan → staging → production |

---

## 🏗️ Architecture

```mermaid
graph TD
    A[PDF Document] --> B[Ingestion Pipeline]
    B --> C[Text Chunks]
    B --> D[Tables → Markdown]
    B --> E[Images → Vision LLM]
    C --> F[Embeddings: BGE-small 384-dim]
    D --> F
    E --> F
    F --> G[Qdrant: 3 Collections]
    G --> H[Multi-modal Retrieval]
    H --> I[RRF Fusion]
    I --> J[Cross-Encoder Rerank]
    J --> K[Groq LLM + Citations]
    K --> L[Langfuse Tracing]
    L --> M[RAGAS Evaluation]
```

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.10+**
- **Groq API Key** (free at [console.groq.com/keys](https://console.groq.com/keys))
- **Azure Subscription** (for enterprise features)

### 1. Install & Configure
```bash
git clone https://github.com/asif684/Multi-Model-RAG-with-Evaluation.git
cd Multi-Model-RAG-with-Evaluation
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add: GROQ_API_KEY=your_key_here
```

### 2. Initialize & Ingest
```bash
# Initialize system (creates Qdrant collections, checks config)
python -m src.cli.main init

# Ingest a PDF (processes text, tables, images)
python -m src.cli.main ingest data/raw/attention_is_all_you_need.pdf

# Or ingest your own document
python -m src.cli.main ingest path/to/your/document.pdf
```

### 3. Query with Citations
```bash
# Interactive query
python -m src.cli.main query "What is the attention mechanism?"

# With options
python -m src.cli.main query "How does multi-head attention work?" \
  --top-k 5 --modality text table --no-rerank

# Stream response
python -m src.cli.main query "Explain transformers" --stream
```

### 4. Evaluate Quality
```bash
# Run RAGAS evaluation on ground truth
python -m src.cli.main evaluate data/eval/ground_truth.json

# Output:
# ┌─────────────────────────────────────────────────────────────┐
│                    CUSTOM RAG EVALUATION RESULTS              │
├──────────────────────────┬────────────────────────────────────┤
│ faithfulness             │ 0.87                               │
│ answer_relevancy         │ 0.91                               │
│ context_precision        │ 0.84                               │
│ context_recall           │ 0.79                               │
│ context_relevancy        │ 0.88                               │
├──────────────────────────┼────────────────────────────────────┤
│ AVERAGE                  │ 0.85                               │
└──────────────────────────┴────────────────────────────────────┘
```

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     DOCUMENT INGESTION                          │
│  ┌─────────────┐  ┌─────────────┐  ┌────────────────────────┐  │
│  │   Text      │  │   Tables    │  │     Images               │  │
│  │  (chunks)   │  │  (Markdown) │  │  (Vision LLM → desc)     │  │
│  └──────┬──────┘  └──────┬──────┘  └───────────┬──────────────┘  │
└─────────┼────────────────┼─────────────────────┼─────────────────┘
          ▼                ▼                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                    EMBEDDING GENERATION                         │
│              BAAI/bge-small-en-v1.5 (384-dim)                   │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                  QDRANT VECTOR DATABASE                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ text_chunks  │  │ table_chunks │  │ image_chunks │          │
│  │  (384-dim)   │  │  (384-dim)   │  │  (384-dim)   │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│              RETRIEVAL + RERANKING PIPELINE                     │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  Multi-Modal Retrieval (RRF Fusion)                     │   │
│  │  → Cross-Encoder Reranking (ms-marco-MiniLM-L-6-v2)    │   │
│  │  → Top-K with citations                                 │   │
│  └─────────────────────────────────────────────────────────┘   │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│              ANSWER GENERATION (Groq Llama 3.1 70B)             │
│  • Context-aware with [modality:page] citations                 │
│  • Streaming support                                            │
│  • "I don't know" when context insufficient                     │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│              LANGFUSE OBSERVABILITY                             │
│  • Traces, spans, generations  • Cost/latency tracking         │
│  • User feedback  • Prompt versioning  • Evaluation logging    │
└────────────────────────┴────────────────────────────────────────┘
```

---

## 🎯 CLI Commands Reference

```bash
# ─── System ───
python -m src.cli.main init                    # Initialize system
python -m src.cli.main stats                   # Show vector store stats

# ─── Ingestion ───
python -m src.cli.main ingest FILE.pdf         # Ingest PDF
python -m src.cli.main ingest FILE.pdf --doc-id my-doc  # Custom ID
python -m src.cli.main ingest FILE.pdf --no-images --no-tables  # Skip modalities

# ─── Query ───
python -m src.cli.main query "your question"
python -m src.cli.main query "question" --top-k 10 --modality text table
python -m src.cli.main query "question" --no-rerank --stream

# ─── Evaluation ───
python -m src.cli.main evaluate ground_truth.json --output results.json

# ─── System ───
python -m src.cli.main stats                   # Vector store stats
python -m src.cli.main serve                   # Start FastAPI server
```

---

## ⚙️ Configuration

### Environment Variables (`.env`)

```bash
# ─── Required ───
GROQ_API_KEY=your_groq_api_key_here

# ─── Optional: Langfuse Observability ───
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com

# ─── Azure (Enterprise) ───
AZURE_TENANT_ID=
AZURE_CLIENT_ID=
AZURE_CLIENT_SECRET=
AZURE_SUBSCRIPTION_ID=
AZURE_RESOURCE_GROUP=rag-rg
AZURE_LOCATION=eastus

# Azure Container Registry
ACR_REGISTRY_NAME=
ACR_RESOURCE_GROUP=
ACR_USERNAME=
ACR_PASSWORD=

# Virtual Machines / VMSS
AZURE_VM_RESOURCE_GROUP=
AZURE_VM_NAME=
```

### Configuration File (`config.yaml`)

All settings centralized in `config.yaml`:
- Embedding model, chunking, retrieval parameters
- LLM model, temperature, max tokens
- Qdrant connection, collection names
- Retrieval: top_k, rerank_top_k, RRF_k
- Chunking strategy, separators
- Evaluation metrics, test set size
- Logging, Azure, ACR, VMSS settings

---

## 🔐 Enterprise Features Deep Dive

### 🔐 Microsoft Entra ID Authentication
```python
from azure.auth import EntraAuth, get_entra_auth

auth = get_entra_auth()

# Service Principal (daemon)
token = auth.get_token("https://management.azure.com/.default")

# User token validation
claims = auth.validate_token(user_token)
if auth.has_role(claims, "RAG.Admin"):
    # Admin access granted
    pass
```

### 🛡️ Azure RBAC Management
```python
from azure.rbac import AzureRBAC, BuiltInRole

rbac = AzureRBAC(subscription_id="xxx")

# Assign role
rbac.assign_role(
    principal_id="sp-object-id",
    role_name=BuiltInRole.CONTRIBUTOR,
    scope="/subscriptions/xxx/resourceGroups/my-rg"
)

# Check permissions
if rbac.check_permission(user_id, "Microsoft.Storage/storageAccounts/write", scope):
    # Has write access
    pass
```

### 📦 Azure Container Registry
```python
from azure.acr import ACRManager

acr = ACRManager(resource_group="rg", registry_name="myregistry")

# Build & push
result = acr.build_and_push(
    dockerfile_path="Dockerfile",
    image_name="rag-app",
    tag="v1.0.0"
)

# Scan for vulnerabilities
results = acr.scan_image("rag-app", "latest")
```

### 🖥️ VM / VMSS Deployment
```python
from azure.vm import VMManager, VMConfig, NetworkConfig

vm = VMManager()

# Create network
network = vm.create_complete_network(
    vnet_name="rag-vnet",
    subnet_name="rag-subnet",
    public_ip_name="rag-pip",
    nsg_name="rag-nsg"
)

# Create VM
vm_config = VMConfig(
    name="rag-app",
    vm_size="Standard_D4s_v3",
    admin_username="azureuser",
    ssh_key_path="~/.ssh/id_rsa.pub"
)
vm.create_vm(vm_config)

# Or VMSS for auto-scaling
vmss_config = VMScaleSetConfig(
    name="rag-vmss",
    instance_count=3,
    max_instances=10,
    vm_size="Standard_D4s_v3"
)
vm.create_vmss(vmss_config, network_config, vm_config)
```

---

## 📦 Deployment Guide

### Local Development
```bash
# Start dependencies
docker-compose up -d

# Start API server
python -m src.cli.main serve
# → http://localhost:8000/docs
```

### Azure Infrastructure (Bicep)
```bash
# Deploy infrastructure
az deployment sub create \
  --location eastus \
  --template-file infrastructure/bicep/main.bicep \
  --parameters \
    resourceGroupName=rag-rg \
    acrName=myregistry \
    vmssName=rag-vmss \
    sshPublicKey="$(cat ~/.ssh/id_rsa.pub)"
```

### CI/CD Pipeline
The GitHub Actions workflow (`.github/workflows/ci-cd.yml`) handles:
1. **Lint & Test** → Ruff, Black, isort, pytest
2. **Docker Build** → Multi-arch build → ACR push
3. **Security Scan** → Trivy vulnerability scan, Hadolint
4. **Staging Deploy** → Azure Container Instances
5. **Production Deploy** → VMSS rolling update
6. **Notifications** → Slack, GitHub Release

---

## 📁 Project Structure

```
Multi-Model-RAG-with-Evaluation/
├── .github/workflows/ci-cd.yml     # CI/CD pipeline
├── infrastructure/
│   ├── bicep/main.bicep           # Azure IaC (Bicep)
│   ├── terraform/main.tf          # Azure IaC (Terraform)
│   ├── docker/
│   │   ├── Dockerfile             # Multi-stage build
│   │   └── docker-compose.yml     # Local dev + prod
│   └── scripts/vmss-setup.sh      # VMSS initialization
├── src/
│   ├── config.py                  # Config management (YAML + env)
│   ├── observability/
│   │   └── langfuse_client.py     # Langfuse integration
│   ├── azure/
│   │   ├── auth.py                # Entra ID authentication
│   │   ├── rbac.py                # Azure RBAC management
│   │   ├── acr.py                 # Container Registry
│   │   └── vm.py                  # VM/VMSS management
│   ├── ingestion/                 # PDF parsing pipeline
│   ├── embeddings/                # BGE-small embeddings
│   ├── vector_store/              # Qdrant client
│   ├── retrieval/                 # RRF + cross-encoder reranking
│   ├── generation/                # Groq LLM with citations
│   ├── pipeline/                  # End-to-end RAG pipeline
│   ├── evaluation/                # Custom RAGAS metrics
│   ├── cli/                       # Click CLI commands
│   └── api/                       # FastAPI server
├── tests/
│   ├── test_step*.py              # 11 step-by-step verification
│   └── test_step11_cli.py         # CLI/API tests
├── infrastructure/
│   ├── bicep/main.bicep          # Azure IaC (Bicep)
│   ├── terraform/main.tf          # Terraform alternative
│   ├── docker/                    # Dockerfile + compose
│   └── scripts/vmss-setup.sh     # VMSS init script
├── .github/workflows/ci-cd.yml    # CI/CD pipeline
├── .gitignore                     # Security: protects secrets
├── .env.example                   # Environment template
├── config.yaml                    # Central configuration
├── requirements.txt               # Dependencies
├── docker-compose.yml             # Qdrant + UI + RAG app
└── README.md
```

---

## 🧪 Testing

```bash
# Run all step-by-step verification tests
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

# Or run all
pytest tests/ -v
```

---

## 📊 Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Faithfulness** | Answer consistency with retrieved contexts | > 0.8 |
| **Answer Relevancy** | Answer relevance to question | > 0.8 |
| **Context Precision** | Relevant contexts at top ranks | > 0.7 |
| **Context Recall** | Ground truth coverage by contexts | > 0.7 |
| **Context Relevancy** | Context relevance to question | > 0.7 |

---

## 🛡️ Security

- **No hardcoded secrets** — All via environment variables
- **`.gitignore`** protects `.env`, data, cache, keys
- **Entra ID** for authentication (no shared secrets)
- **ACR** with customer-managed keys (Premium SKU)
- **Qdrant** with API key support
- **Network policies** via NSG rules

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- [Unstructured.io](https://unstructured.io/) — PDF parsing
- [Qdrant](https://qdrant.tech/) — Vector database
- [Groq](https://groq.com/) — Free LLM API
- [Langfuse](https://langfuse.com/) — Observability
- [Sentence Transformers](https://www.sbert.net/) — Embeddings
- [Azure](https://azure.microsoft.com/) — Cloud infrastructure

---

<p align="center">
  <strong>Built with ❤️ for production RAG systems</strong>
</p>

<p align="center">
  <a href="https://github.com/asif684/Multi-Model-RAG-with-Evaluation/issues">Report Bug</a> ·
  <a href="https://github.com/asif684/Multi-Model-RAG-with-Evaluation/discussions">Discussions</a> ·
  <a href="https://github.com/asif684/Multi-Model-RAG-with-Evaluation/pulls">Contribute</a>
</p>