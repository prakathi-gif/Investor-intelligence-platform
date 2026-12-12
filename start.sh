#!/usr/bin/env bash
set -e

PORT="${PORT:-7860}"
OLLAMA_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:11434/v1}"
EMBED_MODEL="${OLLAMA_EMBEDDING_MODEL:-nomic-embed-text}"

# Start built-in Ollama server if using local loopback inside the same container (e.g. HF Spaces)
if [[ "$OLLAMA_URL" == *"127.0.0.1"* || "$OLLAMA_URL" == *"localhost"* ]]; then
  if command -v ollama >/dev/null 2>&1; then
    echo "Starting local Ollama server..."
    ollama serve >/tmp/ollama.log 2>&1 &

    # Wait up to 20s for Ollama API to accept connections
    for _ in $(seq 1 20); do
      if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done

    # Ensure embedding model is pulled in background if not yet cached
    if ! ollama list 2>/dev/null | grep -q "${EMBED_MODEL}"; then
      echo "Pulling ${EMBED_MODEL} in background..."
      ollama pull "${EMBED_MODEL}" >/tmp/ollama-pull.log 2>&1 &
    fi
  fi
fi

echo "Starting FastAPI on port ${PORT}..."
exec uvicorn app:app --host 0.0.0.0 --port "${PORT}"

