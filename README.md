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

## Local Setup & Run

**Prerequisites:** Python 3.12+, [Ollama](https://ollama.com), and a free [Groq API key](https://console.groq.com/keys).

```bat
:: 1. Pull embedding model & set up Python environment
ollama pull nomic-embed-text
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

:: 2. Configure .env (add your GROQ_API_KEY)
copy .env.example .env

:: 3. Ingest PDFs (use --sync to process only new/changed files)
python -m ingestion.ingest_documents

:: 4. Start the app -> open http://localhost:8000
python app.py
```

**Evaluate RAG quality:**
```bat
python -m rag.evaluate          :: offline retrieval metrics
python -m rag.evaluate --live   :: retrieval + live generation metrics
```

**Main API routes:** `GET /` · `GET /api/metrics` · `POST /api/upload` · `POST /api/chat` · `POST /api/chat/stream` · `GET /api/monitoring` · `POST /api/feedback` · `GET /health`

---

## Deployment Options

* **Render (Free Cloud — Live):** Deployed via [render.yaml](render.yaml) at https://investor-intelligence-platform.onrender.com.  
  On [dashboard.render.com](https://dashboard.render.com), select **New + → Blueprint**, connect this repo (`main`), and add `GROQ_API_KEY`.
* **Local Kubernetes (Docker Desktop):** Enable Kubernetes in Docker Desktop, then run:
  ```bat
  docker build -t invint:latest .
  kubectl create secret generic invint-secrets --from-literal=GROQ_API_KEY=your-groq-api-key --dry-run=client -o yaml | kubectl apply -f -
  kubectl apply -f k8s/pvc.yaml
  kubectl apply -f k8s/deployment.yaml
  kubectl apply -f k8s/service.yaml
  kubectl port-forward svc/invint 8080:8000
  ```
  Open **`http://localhost:8080`**.
* **Docker Compose (Local):** Run `docker compose up --build` and open **`http://localhost:8000`**.
* **Hugging Face Spaces / Azure AKS (Optional):** [Dockerfile](Dockerfile) + [start.sh](start.sh) support HF Spaces Docker SDK (requires HF PRO plan), and [.github/workflows/deploy.yaml](.github/workflows/deploy.yaml) provides manual `workflow_dispatch` AKS deployment.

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
