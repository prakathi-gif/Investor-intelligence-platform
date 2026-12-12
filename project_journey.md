# AI-Powered Investor Intelligence Platform

> End-to-end Financial Document Intelligence Platform built with FastAPI, Jinja2, Ollama/Groq (with optional Azure OpenAI, Azure AI Search, and Azure PostgreSQL), SQLite vector & KPI storage, Docker, and Kubernetes.

---

## Project Goal

Build an enterprise-grade application capable of:

* Processing financial reports (10-K / annual report PDFs)
* Extracting key financial insights and structured KPIs
* Generating analytics dashboards and company comparisons
* Supporting grounded RAG-based financial research with page-level citations
* Deploying via Docker Compose, Render, Hugging Face Spaces, and Kubernetes (local K8s / optional AKS)

---

## Phase 1: Project Planning

Status: Completed

Activities:

* Selected Financial Statement Analysis as the use case.
* Chose annual reports (10-K / summaries) as the primary data source.
* Selected Apple, Microsoft, Tesla, and Google (Alphabet) 2024 reports.
* Defined RAG + Dashboard architecture approach.
* Decided to build an Investor Intelligence Platform instead of a standalone chatbot.

---

## Phase 2: Dataset Preparation

Status: Completed

Activities:

* Collected annual reports and stored PDF files under:

```text
data/raw_pdfs/
```

* Included `2024_Apple.pdf`, `2024_Google.pdf`, `2024_Microsoft.pdf`, and `2024_Tesla.pdf`.

---

## Phase 3: PDF to Markdown Conversion

Status: Completed

Module:

```text
ingestion/pdf_to_markdown.py
```

Objective:

Convert annual report PDFs into markdown format with `<!-- page: N -->` markers for downstream chunking and citation tracking.

Library:

```text
PyMuPDF4LLM
```

Output:

```text
data/markdown/
```

---

## Phase 4: Size-Bounded Semantic Chunking

Status: Completed

Module:

```text
ingestion/semantic_chunker.py
```

Objective:

Generate semantically meaningful, page-tagged chunks capped at `MAX_CHUNK_CHARS = 1800` (`CHUNK_OVERLAP_CHARS = 200`) to prevent oversized financial tables from exceeding LLM token budgets.

Libraries:

```text
LangChain SemanticChunker + RecursiveCharacterTextSplitter
```

---

## Phase 5: Multi-Provider LLM & Embedding Integration

Status: Completed

Modules:

```text
llm/azure_openai.py
vectorstore/__init__.py
```

Objective:

Centralize LLM and embedding initialization with zero-cost local/free-tier defaults and optional Azure support.

Deliverables:

* Local embeddings via Ollama (`nomic-embed-text`, 768-dim) with Gemini (`gemini-embedding-001`), Azure OpenAI, and local hash fallbacks
* Chat & structured KPI extraction via Groq (`openai/gpt-oss-120b`) with Gemini, Ollama, and Azure OpenAI support
* Rate-limit retry backoff and resilient JSON fallback parsing

---

## Phase 6: Indexed Vector Store & Hybrid Retrieval

Status: Completed

Modules:

```text
vectorstore/sqlite_store.py
rag/reranker.py
rag/context_optimizer.py
```

Objective:

Store document chunks and float32 vector BLOBs for fast hybrid cosine + stopword-filtered keyword search, Stage-2 reranking, and token-budgeted context optimization.

Deliverables:

* `SQLiteVectorStore` (`data/vector_index.db`) with indexed `(LOWER(company), year)` metadata and optional `AzureAISearchVectorStore`
* Stage-2 reranker (`rerank_documents`) with proximity, bigram overlap, numeric matching, and financial table alignment
* Context deduplication and line-level pruning (`optimize_context`)

---

## Phase 7: Multi-Pass KPI Extraction

Status: Completed

Module:

```text
rag/kpi_extractor_rag.py
```

Objective:

Extract financial KPIs using multi-pass Retrieval-Augmented Generation (RAG) and Pydantic schemas.

KPIs:

* Revenue, Net Income, Operating Income, Operating Cash Flow
* Total Assets, Total Liabilities
* Top Risk Factors & Top Growth Drivers

---

## Phase 8: Relational Metrics & Monitoring Storage

Status: Completed

Modules:

```text
database/postgres_sql.py
database/save_metrics.py
database/metrics.py
database/monitoring.py
```

Objective:

Store extracted KPIs, file ingestion SHA-256 hashes, query telemetry, and user feedback in SQLite (`data/investor_intelligence.db`) via SQLAlchemy (with optional Azure PostgreSQL).

---

## Phase 9: FastAPI Backend & Streaming APIs

Status: Completed

Modules:

```text
app.py
routes/dashboard.py
routes/ingestion.py
routes/chat.py
routes/monitoring.py
routes/health.py
```

Endpoints:

* `GET /` & `GET /metrics` — Dashboard & deduplicated company KPI metrics
* `POST /api/ingest` — Upload and incrementally ingest PDF reports
* `POST /api/chat` & `POST /api/chat/stream` — Multi-turn RAG Q&A with answer validation and source citations
* `GET /api/monitoring` & `POST /api/feedback` — Latency, groundedness, and user feedback tracking
* `GET /health` — Readiness/liveness health probe

---

## Phase 10: Interactive Dashboard UI

Status: Completed

Templates & Assets:

```text
templates/dashboard.html
static/style.css
```

Features:

* KPI overview & company-to-company comparison cards (uniformly formatted as `$#,###M`)
* Company deep-dive inspector (Risk Factors & Growth Drivers)
* Drag-and-drop PDF upload
* Collapsible right-side conversational AI Analyst panel with multi-turn memory and expandable PDF/page citations

---

## Phase 11: RAG Evaluation & Answer Validation

Status: Completed

Modules:

```text
rag/validator.py
rag/evaluate.py
data/eval_report.json
```

Objective:

Verify numerical/factual grounding (`validate_answer`) and benchmark retrieval + live generation quality across Apple, Microsoft, Tesla, and Google (`Context Precision`, `Context Recall`, `Faithfulness`, and `Answer Relevancy`).

---

## Phase 12: Containerization & CI/CD

Status: Completed

Deliverables:

* `Dockerfile` & `start.sh` (starts Ollama + FastAPI, supports port `7860` / `8000`)
* `docker-compose.yml` (multi-container Ollama + FastAPI setup)
* `render.yaml` (Render Blueprint deployment)
* `.github/workflows/ci.yml` (automated Python verification checks on push/PR)

---

## Phase 13: Kubernetes Deployment Manifests

Status: Completed (Ready for Cluster Apply)

Deliverables:

* `k8s/deployment.yaml` (health probes, PVCs for data & Ollama models, secret injection)
* `k8s/pvc.yaml`
* `k8s/service.yaml`
* `.github/workflows/deploy.yaml` (manual `workflow_dispatch` for optional AKS rollout)
