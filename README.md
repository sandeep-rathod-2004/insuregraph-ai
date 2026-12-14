# 🛡️ InsureGraph AI
### Evidence-Grounded Insurance Document Intelligence & LLM Evaluation Platform

<p align="center">
  <strong>Transform complex insurance documents into searchable knowledge, connected relationships, and evidence-grounded AI answers.</strong>
</p>

<p align="center">
  <a href="https://insuregraph-ai-seven.vercel.app/">
    <img src="https://img.shields.io/badge/🚀_Live_Demo-Visit_Application-6C5CE7?style=for-the-badge" alt="Live Demo"/>
  </a>
  <a href="https://github.com/sandeep-rathod-2004/insuregraph-ai">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub"/>
  </a>
  <a href="https://insuregraph-api.onrender.com/docs">
    <img src="https://img.shields.io/badge/API-Swagger_Docs-85EA2D?style=for-the-badge&logo=swagger&logoColor=black" alt="API Docs"/>
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?style=flat-square&logo=react&logoColor=black"/>
  <img src="https://img.shields.io/badge/TypeScript-Language-3178C6?style=flat-square&logo=typescript&logoColor=white"/>
  <img src="https://img.shields.io/badge/Vite-Build_Tool-646CFF?style=flat-square&logo=vite&logoColor=white"/>
  <img src="https://img.shields.io/badge/Generative_AI-LLM_Integration-8E44AD?style=flat-square"/>
</p>

---

## 📌 Overview

**InsureGraph AI** is a document intelligence and LLM evaluation platform designed to organize complex insurance information and make it easier to search, understand, and analyze.

Insurance policies, claims, and supporting documents often contain large amounts of unstructured information. Finding relevant facts, identifying relationships, and validating AI-generated answers can be time-consuming.

InsureGraph AI addresses this engineering challenge through a unified workspace that combines:

- 📄 Document ingestion and text extraction
- 🧠 AI-powered information extraction
- 🔎 Evidence-based document retrieval
- 💬 Document-grounded AI conversations
- 🕸️ Knowledge graph exploration
- 📊 LLM evaluation and performance metrics
- 🗂️ Versioned golden datasets
- 🔐 User authentication and document ownership

The application is an engineering portfolio project and is **not an insurance decision-making or production claims-processing system**.

## 🌟 Key Features

### 📄 1. Intelligent Document Processing

Upload and process insurance-related documents through a centralized workspace.

- PDF and supported document ingestion
- Text extraction and chunk generation
- OCR processing paths
- Password-protected PDF support
- File-size validation and structured errors
- Document processing status tracking
- Retained source files for retry workflows

### 🧠 2. AI-Powered Information Extraction

Extract structured information from unstructured documents.

- Insurance-related entities and information
- Structured extraction using Pydantic validation
- Gemini as the default AI provider
- Optional OpenAI provider
- Bounded retries and token usage accounting
- Evidence checks and extraction metadata

### 🔍 3. Evidence-Grounded Retrieval

Retrieve relevant information from uploaded documents.

- TF-IDF-based retrieval
- Optional Chroma vector database
- Optional Sentence Transformers
- Document-scoped retrieval
- Authenticated user-level data isolation
- Source-linked retrieval results

### 💬 4. AI Assistant

Ask questions about uploaded documents and inspect the supporting evidence.

- Document-grounded question answering
- Retrieved source chunks
- Citation-aware answers
- General AI answers distinguished from document-grounded answers
- Insufficient-evidence handling
- Provider error handling

### 🕸️ 5. Knowledge Graph

Explore connections between extracted insurance entities and documents.

- NetworkX-based graph operations
- Breadth-First Search (BFS)
- Depth-First Search (DFS)
- Shortest-path operations
- Document-to-entity MENTIONS relationships
- Extracted and inferred relationship labels
- Evidence references for graph relationships

### 📊 6. LLM Evaluation

Evaluate extraction and retrieval behavior using labeled examples.

- Versioned golden datasets
- Extraction evaluation
- Retrieval evaluation
- Exact-match metrics
- Optional embedding similarity
- Advisory LLM judging
- Separately stored human evaluation ratings
- Metric methods and evaluation evidence

### ⚙️ 7. Background Processing

Support asynchronous processing for larger documents.

- Celery task processing
- Redis-compatible message broker
- PostgreSQL-backed job states
- Job leases and heartbeat tracking
- Stale-job recovery
- Retryable source files
- Configurable asynchronous processing threshold

### 🔐 8. Authentication & Security

- JWT bearer authentication
- User-specific document ownership
- Protected API endpoints
- Request rate limiting
- Server-side AI provider credentials
- Source-file access through authenticated endpoints

---

## 🏗️ Architecture

The application follows a React frontend and FastAPI backend architecture.

```mermaid
flowchart TD
    A["👤 User"] --> B["⚛️ React + TypeScript Frontend"]
    B --> C["🚀 FastAPI Backend"]
    C --> D["🔐 JWT Authentication"]
    C --> E["📄 Document Processing"]
    E --> F["📝 Text Extraction and Chunking"]
    F --> G["🔎 Retrieval Engine"]
    F --> H["🕸️ NetworkX Knowledge Graph"]
    G --> I["🤖 Gemini / OpenAI"]
    I --> J["💬 Evidence-Grounded Answers"]
    C --> K["🐘 PostgreSQL / SQLite"]
    C --> L["📦 Supabase Storage"]
    E --> M["⚙️ Celery + Redis-compatible Broker"]
    C --> N["📊 Evaluation Engine"]
```

### Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python 3.12, FastAPI |
| Database | PostgreSQL, SQLite |
| ORM & Migrations | SQLAlchemy, Alembic |
| AI Providers | Google Gemini, OpenAI |
| Retrieval | TF-IDF, Chroma, Sentence Transformers |
| Knowledge Graph | NetworkX |
| Background Jobs | Celery, Redis-compatible broker |
| Authentication | JWT |
| Testing | Pytest, Vitest |
| Deployment | Vercel, Render |

---

## 🔄 How It Works

1. **Upload:** A user uploads an insurance-related document.
2. **Extract:** The backend extracts text and creates document chunks.
3. **Process:** The processing pipeline extracts structured information.
4. **Index:** Extracted content becomes available for retrieval.
5. **Connect:** The knowledge graph organizes document and entity relationships.
6. **Ask:** The user submits a question through the AI Assistant.
7. **Retrieve:** Relevant document chunks are retrieved.
8. **Generate:** The configured AI provider generates an answer with supporting evidence.
9. **Evaluate:** Labeled examples can be used to assess extraction and retrieval performance.

---

## 🚀 Live Application

| Component | Link |
|---|---|
| 🌐 Frontend | [InsureGraph AI — Live Demo](https://insuregraph-ai-seven.vercel.app/) |
| ⚙️ Backend API | [Render API](https://insuregraph-api.onrender.com/) |
| 📘 API Documentation | [Swagger UI](https://insuregraph-api.onrender.com/docs) |
| 💻 Source Code | [GitHub Repository](https://github.com/sandeep-rathod-2004/insuregraph-ai) |

**Note:** The backend uses a free hosting instance that may spin down during inactivity. Initial requests can take longer while the service wakes up. Availability of external AI providers and background workers depends on their configuration and runtime status.

---

## 💻 Local Installation

### Prerequisites

- Python 3.12
- Node.js 20 or newer
- npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/sandeep-rathod-2004/insuregraph-ai.git

cd insuregraph-ai
```

### 2. Configure the backend

```powershell
cd backend

py -3.12 -m venv .venv

.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

Copy-Item .env.example .env
```

### 3. Configure environment variables

Update `backend/.env`:

```dotenv
AI_PROVIDER=gemini
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TIMEOUT_SECONDS=30
GEMINI_MAX_RETRIES=2

DATABASE_URL=sqlite:///./insuregraph.db
DATABASE_AUTO_CREATE=true

AUTH_ENABLED=true
JWT_SECRET=YOUR_RANDOM_SECRET

CELERY_ENABLED=false
```

Generate a secure JWT secret locally:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Configure your Gemini API key in the backend environment:

```dotenv
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
```

For OpenAI, configure:

```dotenv
AI_PROVIDER=openai
OPENAI_API_KEY=YOUR_OPENAI_API_KEY
OPENAI_MODEL=YOUR_SUPPORTED_MODEL
```

**Security:** Never commit `.env` files, API keys, JWT secrets, or sensitive documents to GitHub.

### 4. Start the backend

From the `backend` directory:

```bash
uvicorn app.main:app --reload
```

Backend:

`http://localhost:8000`

API documentation:

`http://localhost:8000/docs`

### 5. Start the frontend

Open another terminal:

```bash
cd frontend

npm ci

npm run dev
```

Frontend:

`http://localhost:5173`

---

## 🐘 PostgreSQL & Background Workers

For PostgreSQL, configure `DATABASE_URL` and apply migrations:

```powershell
cd backend

alembic upgrade head
```

For optional Celery background processing, configure Redis-compatible broker settings and enable Celery:

```dotenv
CELERY_ENABLED=true
REDIS_URL=YOUR_REDIS_URL
```

Start a worker:

```bash
celery -A app.celery_app.celery_app worker --loglevel=INFO --pool=solo
```

Uploads at or above `ASYNC_PROCESSING_THRESHOLD_MB` are queued for asynchronous processing.

---

## 📊 Reproducible Evaluation

InsureGraph AI includes a versioned synthetic evaluation dataset.

Run offline evaluation from the backend directory:

```powershell
.\.venv\Scripts\python.exe -m app.evaluation --dataset data\samples\golden_dataset.json
```

By default, this uses deterministic local extraction and answer fallback and does not call an AI provider.

To explicitly permit configured provider calls:

```bash
python -m app.evaluation --dataset data/samples/golden_dataset.json --allow-provider
```

See [Evaluation Methodology](./EVALUATION_METHODOLOGY.md) for metric definitions and interpretation.

**Important:** Heuristic overlap and similarity metrics are diagnostic measures, not proof of semantic correctness.

---

## 🧪 Testing

### Backend

```powershell
cd backend

.\.venv\Scripts\python.exe -m pytest -q
```

### Frontend

```bash
cd frontend

npm test

npm run build
```

Additional documentation:

- [Testing Guide](./TESTING.md)
- [Environment Setup](./ENVIRONMENT_SETUP.md)
- [Deployment Guide](./DEPLOYMENT.md)
- [API Documentation](./API_DOCUMENTATION.md)
- [Architecture](./ARCHITECTURE.md)

---

## 🔒 Security & Limitations

InsureGraph AI is an engineering demonstration. Before using it with real insurance or customer information, additional security and operational work is required.

Current known limitations include:

- Original files and extracted text are not application-encrypted at rest.
- Authentication does not currently include MFA, email verification, password recovery, or role-based access control.
- Rate limiting is process-local.
- OCR requires a working Tesseract installation.
- Live AI provider integration must be independently verified.
- Embedding similarity and LLM-judge scores are not proof of answer correctness.
- Production-grade observability and malware scanning are not implemented as active services.
- Optional Neo4j and other infrastructure integrations are not active application services.

Use synthetic, non-sensitive documents for demonstrations.

---

## 🗺️ Future Improvements

Potential areas for further development:

- Interactive graph visualization
- Advanced document comparison
- Improved evaluation dashboards
- Human-in-the-loop review workflows
- More comprehensive observability
- Stronger document protection and access controls
- Expanded automated integration testing

---

## 👨‍💻 Author

**Sandeep Rathod**

B.Tech — Computer Science and Engineering

Interested in Full Stack Development, AI Engineering, Generative AI, and building practical AI-powered applications.

<p>
  <a href="https://github.com/sandeep-rathod-2004">
    <img src="https://img.shields.io/badge/GitHub-Sandeep_Rathod-181717?style=for-the-badge&logo=github" alt="GitHub Profile"/>
  </a>
</p>

---

## ⭐ Support

If you find this project interesting, consider giving the repository a ⭐ on GitHub.

<p align="center">
  <strong>Built with Python, React, and Generative AI.</strong><br/>
  <sub>Turning unstructured insurance documents into connected, evidence-grounded intelligence.</sub>
</p>