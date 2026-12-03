# Multi-Model RAG with Evaluation

A complete multi-modal RAG (Retrieval-Augmented Generation) system that handles text, tables, and images from PDF documents. Built with free LLMs (Groq API), local embeddings, Qdrant vector database, and custom RAGAS evaluation.

## 🚀 Features

### Core RAG Capabilities
- **Multi-modal PDF Processing**: Extract text, tables (as Markdown), and images from PDFs
- **Vision LLM Image Description**: Uses Groq's Llama 3.2 Vision to describe images
- **Vector Search**: Qdrant vector database with cosine similarity
- **Cross-Encoder Reranking**: Improves retrieval relevance with ms-marco-MiniLM-L-6-v2
- **Free LLM Generation**: Groq API (Llama 3.1 70B) for answer generation with citations
- **Custom RAGAS Evaluation**: Faithfulness, Answer Relevancy, Context Precision/Recall/Relevancy
- **CLI & API**: Full command-line interface and FastAPI server

### 🏢 Enterprise Features

#### 🔐 Authentication & Authorization
- **Microsoft Entra ID (Azure AD) Integration**: Complete authentication with multiple flows
  - Client Credentials (Service Principal)
  - Authorization Code Flow (Web Apps)
  - Device Code Flow (CLI/Headless)
  - Interactive Browser (Development)
  - Managed Identity (Azure VM, App Service, AKS)
  - Azure CLI (Local Development)
- **Azure RBAC Integration**: Fine-grained access control
  - Role assignment management (create, list, delete)
  - Built-in and custom role definitions
  - Scope management (subscription, resource group, resource)
  - Service principal management
  - Conditional access policies (ABAC)
  - Privileged Identity Management (PIM) support

#### 📦 Container Registry & Deployment
- **Azure Container Registry (ACR) Management**
  - Registry lifecycle management
  - Image build, push, pull with Docker
  - Vulnerability scanning integration (Microsoft Defender for Cloud)
  - Webhook configuration for CI/CD
  - Geo-replication management
  - Access control (admin user, tokens, managed identities)
  - Customer-managed key encryption (Premium SKU)

- **Azure Virtual Machine Deployment**
  - VM creation with custom images or marketplace images
  - VMSS (Virtual Machine Scale Sets) for auto-scaling
  - Network configuration (VNet, Subnet, NSG, Public IP)
  - Managed disks with encryption
  - Extensions (Custom Script, Docker, Monitoring)
  - Availability sets and zones
  - Spot instances for cost optimization
  - SSH key management

#### 🔍 Observability & Monitoring
- **Langfuse Integration** for LLM Observability
  - Automatic tracing of LLM calls (generation, retrieval, reranking)
  - Cost and latency tracking
  - User feedback collection
  - Prompt versioning
  - Evaluation metrics logging

#### 🚀 CI/CD Pipeline
- **GitHub Actions Workflow** with:
  - Automated linting, testing, and security scanning
  - Docker image build and push to ACR
  - Security scanning (Trivy, Hadolint)
  - Staging and production deployment
  - Automated health checks and smoke tests
  - Slack notifications and GitHub releases

#### ☁️ Infrastructure as Code
- **Bicep Templates** for complete Azure infrastructure:
  - Azure Container Registry (Premium SKU with encryption)
  - Key Vault for secrets management
  - Virtual Network with subnets and NSG
  - Load Balancer with health probes
  - VM Scale Set with auto-scaling
  - ACR geo-replication and encryption
  - Key Vault integration for secrets
  - VMSS with Docker extension and custom scripts

---

## 🏗️ Architecture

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
    │
    ▼
┌─────────────────────────────────────┐
│  Langfuse Observability             │
│  - Tracing, Cost, Latency           │
│  - Feedback, Prompts, Eval          │
└─────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Groq API key (free at https://console.groq.com/keys)
- Azure subscription (for enterprise features)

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

---

## 🏗️ Project Structure

```
Multi-Model-RAG-with-Evaluation/
├── .github/workflows/ci-cd.yml     # CI/CD pipeline
├── infrastructure/
│   ├── bicep/main.bicep           # Azure IaC (Bicep)
│   └── scripts/vmss-setup.sh      # VMSS initialization script
├── src/
│   ├── config.py                  # Configuration management
│   ├── observability/
│   │   └── langfuse_client.py     # Langfuse observability
│   ├── azure/
│   │   ├── auth.py                # Microsoft Entra ID auth
│   │   ├── rbac.py                # Azure RBAC management
│   │   ├── acr.py                 # Azure Container Registry
│   │   └── vm.py                  # Azure VM/VMSS management
│   ├── ingestion/                 # PDF parsing pipeline
│   ├── embeddings/                # Sentence-transformers wrapper
│   ├── vector_store/              # Qdrant client
│   ├── retrieval/                 # Multi-modal search + reranking
│   ├── generation/                # Groq LLM with citations
│   ├── pipeline/                  # End-to-end RAG pipeline
│   ├── evaluation/                # Custom RAGAS metrics
│   ├── cli/                       # CLI commands
│   └── api/                       # FastAPI server
├── tests/
│   ├── test_step*.py              # Step-by-step verification
│   └── test_step11_cli.py         # CLI/API tests
├── infrastructure/
│   ├── bicep/main.bicep          # Azure IaC (Bicep)
│   └── scripts/vmss-setup.sh     # VMSS initialization script
├── .github/workflows/ci-cd.yml    # CI/CD pipeline
├── .gitignore                     # Security: protects secrets
├── .env.example                   # Environment template
├── config.yaml                    # Configuration
├── requirements.txt               # Dependencies
├── docker-compose.yml             # Qdrant + UI
└── README.md
```

---

## ⚙️ Configuration

Edit `config.yaml` to customize:
- Embedding model
- LLM model (Groq)
- Retrieval parameters (top_k, rerank_top_k)
- Chunking strategy
- Qdrant settings
- Langfuse settings
- Azure settings

### Environment Variables (.env)
```bash
# Required
GROQ_API_KEY=your_groq_api_key

# Optional - Langfuse Observability
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com

# Azure (for enterprise features)
AZURE_TENANT_ID=
AZURE_CLIENT_ID=
AZURE_CLIENT_SECRET=
AZURE_SUBSCRIPTION_ID=
AZURE_RESOURCE_GROUP=
AZURE_LOCATION=eastus

# ACR
ACR_REGISTRY_NAME=
ACR_USERNAME=
ACR_PASSWORD=
```

---

## 🧪 Testing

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

---

## 🚀 Deployment

### Local Development
```bash
# Start Qdrant
docker-compose up -d

# Start API server
python -m src.cli.main serve
```

### Azure Deployment (Infrastructure as Code)

#### Deploy Infrastructure (Bicep)
```bash
# Login to Azure
az login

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

#### Deploy Application to VMSS
```bash
# SSH into VMSS instance (via bastion or jumpbox)
ssh azureuser@<vmss-public-ip>

# Run setup script
sudo /opt/rag-app/vmss-setup.sh
```

### CI/CD Pipeline
The GitHub Actions workflow (`.github/workflows/ci-cd.yml`) handles:
1. **Lint & Test** - Ruff, Black, isort, pytest
2. **Docker Build & Push** - Multi-arch build to ACR
3. **Security Scan** - Trivy vulnerability scan, Hadolint
4. **Staging Deploy** - Azure Container Instances
5. **Production Deploy** - VMSS rolling update
6. **Notifications** - Slack, GitHub Releases

### Required GitHub Secrets
```bash
AZURE_SUBSCRIPTION_ID
AZURE_RESOURCE_GROUP
AZURE_LOCATION
AZURE_CREDENTIALS          # Service principal JSON
ACR_REGISTRY_NAME
ACR_RESOURCE_GROUP
ACR_USERNAME
ACR_PASSWORD
GROQ_API_KEY
LANGFUSE_PUBLIC_KEY
LANGFUSE_SECRET_KEY
LANGFUSE_HOST
SLACK_WEBHOOK_URL          # Optional
```

---

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Faithfulness | Answer consistency with retrieved contexts |
| Answer Relevancy | Answer relevance to the question |
| Context Precision | Precision of relevant contexts at each rank |
| Context Recall | Coverage of ground truth by contexts |
| Context Relevancy | Relevance of contexts to the question |

---

## 📄 License

MIT License

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests: `python -m pytest tests/ -v`
4. Submit a pull request

---

## 🙏 Acknowledgments

- [Unstructured.io](https://unstructured.io/) for PDF parsing
- [Qdrant](https://qdrant.tech/) for vector database
- [Groq](https://groq.com/) for free LLM API
- [Langfuse](https://langfuse.com/) for observability
- [Sentence Transformers](https://www.sbert.net/) for embeddings
- [Azure](https://azure.microsoft.com/) for cloud infrastructure