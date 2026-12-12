---
title: FinSightAI Investor Intelligence
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# AI-Powered Investor Intelligence Platform

An end-to-end RAG (Retrieval-Augmented Generation) platform for financial report analysis, automated KPI extraction, and conversational document Q&A with page-level source citations — built to run **100% free with no credit card required** using **Ollama** + **Groq** + **SQLite** (with Render cloud deployment and optional Azure support).

* **Live Deployment (Render):** https://investor-intelligence-platform.onrender.com *(Free tier may take ~30–50s to wake from idle)*

---

## Key Features

* **PDF Ingestion & Smart Chunking:** Converts 10-K/annual report PDFs to Markdown with `<!-- page: N -->` markers (`PyMuPDF4LLM`) and splits them semantically (`SemanticChunker` + `RecursiveCharacterTextSplitter`, capped at `1,800` chars/chunk with `200`-char overlap). Supports incremental SHA-256 sync (`--sync`).
* **Multi-Provider Embeddings:** Uses **Ollama (`nomic-embed-text`, 768-dim)** locally for paragraph-level semantic understanding with zero API rate limits, with automatic fallbacks to Gemini (`gemini-embedding-001`), Azure OpenAI, or offline `LocalHashEmbeddings`.
* **Indexed Hybrid Vector Search & Stage-2 Reranking:** `SQLiteVectorStore` (`data/vector_index.db`) stores float32 vector BLOBs with indexed `(LOWER(company), year)` metadata and vectorized cosine + company-aware stopword-filtered keyword search. `rerank_documents()` (`rag/reranker.py`) applies term proximity, bigram overlap, numeric matching, and financial table alignment before `optimize_context()` deduplicates and prunes context to fit token budgets.
* **Multi-Pass Structured KPI Extraction:** `rag/kpi_extractor_rag.py` uses **Groq (`openai/gpt-oss-120b`)** + Pydantic schemas to populate 6 core metrics (`Revenue`, `Net Income`, `Operating Income`, `Operating Cash Flow`, `Total Assets`, `Total Liabilities`), `Top Risk Factors`, and `Top Growth Drivers` formatted uniformly in `$#,###M`.
* **Grounded Conversational AI Analyst:** Multi-turn chat memory (last 6 turns) via `/api/chat` and `/api/chat/stream` with numeric/factual groundedness validation (`rag/validator.py`) and expandable **source citations** showing PDF filename, page number, and retrieved excerpt.
* **Interactive Dashboard & Telemetry:** FastAPI + Jinja2 UI (`http://localhost:8000`) with drag-and-drop PDF upload, KPI comparison cards, company deep-dive inspector, collapsible chat panel, query latency/groundedness monitoring, and thumbs up/down feedback.

---

## Bundled Dataset & Evaluated RAG Quality

Pre-loaded FY 2024 reports in `data/raw_pdfs/` (and `data/markdown/`):
* `2024_Apple.pdf`
* `2024_Google.pdf`
* `2024_Microsoft.pdf`
* `2024_Tesla.pdf`

Live RAG evaluation (`python -m rag.evaluate --live` with Ollama `nomic-embed-text` + Groq `openai/gpt-oss-120b` across **8 benchmark cases** covering Apple, Microsoft, Tesla, and Google):

| Metric | Score |
| :--- | :--- |
| **Context Recall** | `1.000` |
| **Context Precision** | `0.396` |
| **Faithfulness (Groundedness)** | `0.902` |
| **Answer Relevancy** | `0.923` |

---

## Prerequisites

* Python 3.12+
* [Ollama](https://ollama.com) installed locally (for local 768-dim embeddings)
* A free [Groq API key](https://console.groq.com/keys) (no credit card required)

---

## Local Setup & Run

### 1. Pull the Local Embedding Model
```bash
ollama pull nomic-embed-text
```

### 2. Create & Activate Virtual Environment
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your `GROQ_API_KEY`:
```bat
copy .env.example .env
```

### 4. Ingest PDF Reports
Place PDFs named like `2024_Apple.pdf` in `data/raw_pdfs/` and run:
```bat
python -m ingestion.ingest_documents
```
To ingest **only new or modified PDFs** (tracked by SHA-256 hash):
```bat
python -m ingestion.ingest_documents --sync
```

### 5. Start the Application
```bat
python app.py
```
Open **`http://localhost:8000`** in your browser.

### 6. Evaluate RAG Quality & API Endpoints
Run offline retrieval evaluation (Context Precision & Context Recall):
```bat
python -m rag.evaluate
```
Run full retrieval + live generation evaluation (adds Faithfulness & Answer Relevancy):
```bat
python -m rag.evaluate --live
```

Key API routes:
* `GET /` — Interactive dashboard
* `GET /api/metrics` — Latest deduplicated KPI metrics per company/year
* `POST /api/upload` — Upload and ingest a PDF report
* `POST /api/chat` & `POST /api/chat/stream` — Multi-turn RAG Q&A with citations
* `GET /api/monitoring` & `POST /api/feedback` — Telemetry summary and user feedback
* `GET /health` — Service health, model status, and indexed vector chunk count

---

## Deployment Options

### 1. Free Cloud Deployment (Render — Direct from GitHub, No Credit Card)
* **Live service:** https://investor-intelligence-platform.onrender.com
1. Go to [dashboard.render.com](https://dashboard.render.com) → **New +** → **Blueprint** (uses [render.yaml](render.yaml)).
2. Connect `https://github.com/prakathi-gif/Investor-intelligence-platform` (`main` branch).
3. Enter your `GROQ_API_KEY` when prompted (`render.yaml` configures Python `3.12.8`, `LLM_PROVIDER=groq`, `GROQ_MODEL=openai/gpt-oss-120b`, `AUTO_INGEST_ON_EMPTY=true`, and `/health` health check).
4. *(Optional for cloud neural embeddings on Render instead of local hash fallback:)* add `EMBEDDING_PROVIDER=gemini`, `GEMINI_API_KEY`, and `GEMINI_EMBEDDING_MODEL=gemini-embedding-001`.

### 2. Local Kubernetes Deployment (Docker Desktop / Minikube)
1. Open **Docker Desktop** and ensure **Settings → Kubernetes → Enable Kubernetes** is checked.
2. Build the local image and deploy:
   ```bat
   docker build -t invint:latest .
   kubectl create secret generic invint-secrets --from-literal=GROQ_API_KEY=your-groq-api-key --dry-run=client -o yaml | kubectl apply -f -
   kubectl apply -f k8s/pvc.yaml
   kubectl apply -f k8s/deployment.yaml
   kubectl apply -f k8s/service.yaml
   ```
3. Forward the service port and open **`http://localhost:8080`** (or **`http://localhost:30800`** if NodePort is directly exposed):
   ```bat
   kubectl port-forward svc/invint 8080:8000
   ```

### 3. Docker Compose Deployment (Local)
```bat
docker compose up --build
```
Starts `ollama` + `invint` app containers on **`http://localhost:8000`**.

### 4. Hugging Face Spaces (Docker SDK — Requires PRO Plan)
[Dockerfile](Dockerfile) and [start.sh](start.sh) are pre-configured for Hugging Face Spaces (`sdk: docker`, `app_port: 7860`, automatic `ollama serve` + `nomic-embed-text` pull). Note that Hugging Face Spaces now requires a **PRO** subscription for active Docker SDK / CPU Basic Spaces.

### 5. Optional Azure AKS Deployment
Manual `workflow_dispatch` CI/CD pipeline in [.github/workflows/deploy.yaml](.github/workflows/deploy.yaml) supports optional Azure Container Registry, AKS, Azure OpenAI, Azure AI Search, and Azure PostgreSQL deployments.

---

## Technology Stack

* **Backend & UI:** FastAPI, Uvicorn, Jinja2, HTML/CSS/JS
* **Document Processing:** PyMuPDF4LLM, LangChain `SemanticChunker` & `RecursiveCharacterTextSplitter`
* **Embeddings:** Ollama (`nomic-embed-text`) via OpenAI-compatible API (with Gemini, Azure OpenAI, and `LocalHashEmbeddings` fallbacks)
* **LLM Inference:** Groq (`openai/gpt-oss-120b`) via OpenAI SDK (with Gemini, Ollama, and Azure OpenAI support)
* **Storage:** SQLite (`data/investor_intelligence.db` via SQLAlchemy for KPIs & monitoring; `data/vector_index.db` for float32 vector BLOBs)
* **CI/CD & Hosting:** GitHub Actions (`.github/workflows/ci.yml`), Render (`render.yaml`), Docker Compose, Kubernetes (`k8s/`)

---

## Security Notes

* Never commit `.env` or live API keys to source control (`.env`, `*.db`, and `data/eval_report.json` are ignored in `.gitignore`).
* Use `.env.example` as a safe template when sharing the repository.
