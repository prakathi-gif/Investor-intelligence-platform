# Python 3.12 runtime compatible with Hugging Face Spaces (UID 1000) & local Docker
FROM python:3.12-slim

# System utilities + Ollama installation (requires root)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    zstd \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://ollama.com/install.sh | sh

# Create non-root user UID 1000 (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    LLM_PROVIDER=groq \
    GROQ_MODEL=openai/gpt-oss-120b \
    OLLAMA_EMBEDDING_MODEL=nomic-embed-text \
    OLLAMA_BASE_URL=http://127.0.0.1:11434/v1 \
    OLLAMA_MODELS=/home/user/.ollama/models \
    AUTO_INGEST_ON_EMPTY=true

WORKDIR $HOME/app

COPY --chown=user:user requirements.txt $HOME/app/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . $HOME/app

RUN mkdir -p $HOME/app/data/raw_pdfs $HOME/app/data/markdown $HOME/.ollama/models && \
    sed -i 's/\r$//' $HOME/app/start.sh && \
    chmod +x $HOME/app/start.sh && \
    chmod -R 777 $HOME/app/data $HOME/.ollama

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.getenv(\"PORT\", \"7860\")}/health', timeout=3)" || exit 1

CMD ["bash", "start.sh"]
