---
title: FinSightAI Investor Intelligence
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# AI-Powered Investor Intelligence Platform

An end-to-end RAG (Retrieval-Augmented Generation) platform for financial report analysis, automated KPI extraction, and conversational document Q&A with source citations — configured to run **100% free with no credit card required** using **Ollama** + **Groq** + **SQLite** (with optional Azure cloud support).

---

## Key Features

* **PDF Ingestion & Smart Chunking:** Converts 10-K/annual report PDFs to Markdown (`PyMuPDF4LLM`) and splits them semantically (`SemanticChunker` + `RecursiveCharacterTextSplitter`, ≤ 1,800 chars/chunk).
* **Local Neural Embeddings:** Uses **Ollama (`nomic-embed-text`, 768-dim)** locally for paragraph-level semantic understanding with zero API rate limits.
* **Indexed Vector Database:** `SQLiteVectorStore` (`data/vector_index.db`) stores float32 vector BLOBs with indexed `(company, year)` metadata and vectorized cosine + stopword-filtered keyword hybrid search.
* **Structured KPI Extraction:** Multi-pass RAG extraction via **Groq (`openai/gpt-oss-120b`)** + Pydantic schemas populates 6 core metrics (`Revenue`, `Net Income`, `Operating Income`, `Operating Cash Flow`, `Total Assets`, `Total Liabilities`), `Top Risk Factors`, and `Top Growth Drivers` formatted uniformly in `$#,###M`.
* **Conversational AI Analyst:** Multi-turn chat memory (`history`) with expandable **source citations** showing the exact PDF filename and retrieved excerpt.
* **Interactive Dashboard:** FastAPI + Jinja2 UI (`http://localhost:8000`) with drag-and-drop PDF upload, KPI comparison cards, company deep-dive inspector, and collapsible right-side chat panel.

---

## Prerequisites

* Python 3.12+
* [Ollama](https://ollama.com) installed locally
* A free [Groq API key](https://console.groq.com/keys) (no credit card required)

---

## Setup & Run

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

### 6. Evaluate RAG Quality & Monitor
Run offline retrieval evaluation (Context Precision & Context Recall):
```bat
python -m rag.evaluate
```
Run full retrieval + live generation evaluation (adds Faithfulness & Answer Relevancy):
```bat
python -m rag.evaluate --live
```
Monitoring & health endpoints: `GET /health`, `GET /api/monitoring`, `POST /api/feedback`, `POST /api/chat/stream`.

### 7. Docker Compose Deployment (Local)
```bash
docker compose up --build
```

### 8. Free Cloud Deployment (Render — Direct from GitHub, No Credit Card)
1. Go to [dashboard.render.com](https://dashboard.render.com) → **New +** → **Web Service** (or **Blueprint** using `render.yaml`).
2. Connect `https://github.com/prakathi-gif/Investor-intelligence-platform` (`main` branch).
3. Settings:
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - **Instance Type:** **Free** (512 MB RAM, no card)
4. Under **Environment Variables**, add:
   - `GROQ_API_KEY` = your Groq API key (`gsk_...`)
   - `LLM_PROVIDER` = `groq`
   - `GROQ_MODEL` = `openai/gpt-oss-120b`
   - `AUTO_INGEST_ON_EMPTY` = `true`
   - *(Optional for cloud neural embeddings on Render:)* `EMBEDDING_PROVIDER` = `gemini`, `GEMINI_API_KEY` = your AI Studio key, `GEMINI_EMBEDDING_MODEL` = `gemini-embedding-001`

### 9. Free Cloud Deployment (Hugging Face Spaces — Keeps Ollama, 16 GB RAM)
1. Create a new **Docker** Space on [huggingface.co/new-space](https://huggingface.co/new-space) (free CPU basic: 2 vCPU, 16 GB RAM).
2. Add your `GROQ_API_KEY` under **Settings → Variables and secrets → New secret**.
3. Push this repository to the Space's Git remote (or connect/mirror it). The container automatically starts **Ollama (`nomic-embed-text`)**, runs **FastAPI** on port `7860`, and ingests the sample PDFs in the background.

### 10. Local Kubernetes Deployment (Docker Desktop / Minikube)
1. Open **Docker Desktop** and ensure **Settings → Kubernetes → Enable Kubernetes** is checked.
2. Build the local image and deploy:
   ```bat
   docker build -t invint:latest .
   kubectl create secret generic invint-secrets --from-literal=GROQ_API_KEY=your-groq-api-key --dry-run=client -o yaml | kubectl apply -f -
   kubectl apply -f k8s/pvc.yaml
   kubectl apply -f k8s/deployment.yaml
   kubectl apply -f k8s/service.yaml
   ```
3. Open **`http://localhost:30800`** (or run `kubectl port-forward svc/invint 8080:8000` and open `http://localhost:8080`).

### 8. Free Cloud Deployment (Render — Direct from GitHub, No Credit Card)
1. Go to [dashboard.render.com](https://dashboard.render.com) → **New +** → **Web Service** (or **Blueprint** using `render.yaml`).
2. Connect `https://github.com/prakathi-gif/Investor-intelligence-platform` (`main` branch).
3. Settings:
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - **Instance Type:** **Free** (512 MB RAM, no card)
4. Under **Environment Variables**, add:
   - `GROQ_API_KEY` = your Groq API key (`gsk_...`)
   - `LLM_PROVIDER` = `groq`
   - `GROQ_MODEL` = `openai/gpt-oss-120b`
   - `AUTO_INGEST_ON_EMPTY` = `true`
   - *(Optional for cloud neural embeddings on Render:)* `EMBEDDING_PROVIDER` = `gemini`, `GEMINI_API_KEY` = your AI Studio key, `GEMINI_EMBEDDING_MODEL` = `gemini-embedding-001`

### 9. Free Cloud Deployment (Hugging Face Spaces — Keeps Ollama, 16 GB RAM)
1. Create a new **Docker** Space on [huggingface.co/new-space](https://huggingface.co/new-space) (free CPU basic: 2 vCPU, 16 GB RAM).
2. Add your `GROQ_API_KEY` under **Settings → Variables and secrets → New secret**.
3. Push this repository to the Space's Git remote (or connect/mirror it). The container automatically starts **Ollama (`nomic-embed-text`)**, runs **FastAPI** on port `7860`, and ingests the sample PDFs in the background.

### 10. Local Kubernetes Deployment (Docker Desktop / Minikube)
1. Open **Docker Desktop** and ensure **Settings → Kubernetes → Enable Kubernetes** is checked.
2. Build the local image and deploy:
   ```bat
   docker build -t invint:latest .
   kubectl create secret generic invint-secrets --from-literal=GROQ_API_KEY=your-groq-api-key --dry-run=client -o yaml | kubectl apply -f -
   kubectl apply -f k8s/pvc.yaml
   kubectl apply -f k8s/deployment.yaml
   kubectl apply -f k8s/service.yaml
   ```
3. Open **`http://localhost:30800`** (or run `kubectl port-forward svc/invint 8080:8000` and open `http://localhost:8080`).

---

## Technology Stack

* **Backend & UI:** FastAPI, Uvicorn, Jinja2, HTML/CSS/JS
* **Document Processing:** PyMuPDF4LLM, LangChain `SemanticChunker` & `RecursiveCharacterTextSplitter`
* **Embeddings:** Ollama (`nomic-embed-text`) via OpenAI-compatible API
* **LLM Inference:** Groq (`openai/gpt-oss-120b`) via OpenAI SDK (Gemini, Ollama, and Azure OpenAI also supported)
* **Storage:** SQLite (`data/investor_intelligence.db` for KPIs via SQLAlchemy; `data/vector_index.db` for indexed vectors)
* **Optional Cloud Deployment:** Docker, Azure Kubernetes Service (`k8s/`), Azure AI Search, Azure PostgreSQL

---

## Security Notes

* Never commit `.env` or live API keys to source control (`.env` and `*.db` are ignored in `.gitignore`).
* Use `.env.example` as a safe template when sharing the repository.
