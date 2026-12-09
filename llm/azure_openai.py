import json
import os
import re
import time

import openai
from dotenv import load_dotenv
from openai import AzureOpenAI, OpenAI
from pydantic import BaseModel

from vectorstore.local_store import is_configured

load_dotenv()


def _provider_config(name: str) -> dict | None:
    """Return provider config dict if the named provider is configured, else None."""
    if name == "azure" and all(
        is_configured(os.getenv(k))
        for k in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_CHAT_DEPLOYMENT")
    ):
        return {"model": os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")}

    if name == "groq" and is_configured(os.getenv("GROQ_API_KEY")):
        return {
            "api_key": os.getenv("GROQ_API_KEY"),
            "base_url": "https://api.groq.com/openai/v1",
            "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        }

    if name == "gemini" and is_configured(os.getenv("GEMINI_API_KEY")):
        return {
            "api_key": os.getenv("GEMINI_API_KEY"),
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        }

    if name == "ollama" and is_configured(os.getenv("OLLAMA_MODEL")):
        return {
            "api_key": "ollama",
            "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            "model": os.getenv("OLLAMA_MODEL"),
        }

    if name == "openai" and is_configured(os.getenv("OPENAI_API_KEY")):
        return {
            "api_key": os.getenv("OPENAI_API_KEY"),
            "model": os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        }

    return None


def _resolve_provider() -> tuple[str, dict]:
    """Select the active LLM provider (respecting LLM_PROVIDER if configured)."""
    load_dotenv(override=True)
    preferred = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    order = ["azure", "gemini", "groq", "ollama", "openai"]
    if preferred in order:
        order = [preferred] + [p for p in order if p != preferred]

    for name in order:
        cfg = _provider_config(name)
        if cfg is not None:
            return name, cfg

    return "none", {}


def is_llm_configured() -> bool:
    """Return True if any chat LLM provider is configured."""
    provider, _ = _resolve_provider()
    return provider != "none"


def get_chat_model() -> str | None:
    """Return the active chat model or deployment name."""
    _, cfg = _resolve_provider()
    return cfg.get("model")


def get_openai_client() -> AzureOpenAI | OpenAI:
    """
    Create an OpenAI-compatible client for the active configured provider.
    """
    provider, cfg = _resolve_provider()
    if provider == "azure":
        return AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        )
    if provider in ("gemini", "groq", "ollama"):
        return OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"])
    if provider == "openai":
        return OpenAI(api_key=cfg["api_key"])

    raise RuntimeError(
        "No LLM provider configured. Set GEMINI_API_KEY, GROQ_API_KEY, OLLAMA_MODEL, "
        "OPENAI_API_KEY, or Azure OpenAI settings in .env."
    )


def _normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key.lower())


def _parse_json_fallback(text: str, response_model: type[BaseModel]) -> BaseModel:
    match = re.search(r"\{.*\}", text or "", re.S)
    json_text = match.group(0) if match else (text or "")

    if isinstance(json_text, str) and json_text.strip() in ("null", "None", ""):
        if hasattr(response_model, "model_construct"):
            return response_model.model_construct()
        return response_model.model_validate({})

    try:
        raw_obj = json.loads(json_text)
        if isinstance(raw_obj, dict) and hasattr(response_model, "model_fields"):
            key_map: dict[str, str] = {}
            for fname, finfo in response_model.model_fields.items():
                key_map[_normalize_key(fname)] = fname
                if finfo.alias:
                    key_map[_normalize_key(finfo.alias)] = fname
            normalized = {
                key_map.get(_normalize_key(str(k)), k): v
                for k, v in raw_obj.items()
            }
            return response_model.model_validate(normalized)
    except Exception:
        pass

    if hasattr(response_model, "model_validate_json"):
        return response_model.model_validate_json(json_text)
    return response_model.parse_raw(json_text)


def _retry_delay_seconds(exc: Exception, attempt: int) -> float | None:
    """Return wait seconds if exception is a transient TPM/RPM rate limit, else None."""
    status = getattr(exc, "status_code", None)
    msg = str(exc)
    is_tpm_limit = isinstance(exc, openai.RateLimitError) or status == 429 or (
        status == 413 and "rate_limit_exceeded" in msg and "Requested" not in msg
    )
    if not is_tpm_limit:
        return None
    match = re.search(r"try again in\s+(\d+(?:\.\d+)?)s", msg, re.I)
    if match:
        return float(match.group(1)) + 1.0
    return float(min(60, 15 * (attempt + 1)))


def get_structured_completion(
    prompt: str,
    response_model: type[BaseModel],
    model: str | None = None,
) -> BaseModel:
    """
    Generate structured output using the active LLM provider.
    """
    model = model or get_chat_model()
    client = get_openai_client()

    messages = [
        {"role": "system", "content": "You are an expert financial analyst."},
        {"role": "user", "content": prompt},
    ]

    for attempt in range(3):
        try:
            response = client.beta.chat.completions.parse(
                model=model,
                messages=messages,
                response_format=response_model,
            )
            parsed = response.choices[0].message.parsed
            if parsed is not None:
                return parsed
            break
        except Exception as exc:
            delay = _retry_delay_seconds(exc, attempt)
            if delay is not None and attempt < 2:
                time.sleep(delay)
                continue
            break

    for attempt in range(3):
        try:
            json_fallback = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
            )
            text = json_fallback.choices[0].message.content
            return _parse_json_fallback(text, response_model)
        except Exception as exc:
            delay = _retry_delay_seconds(exc, attempt)
            if delay is not None and attempt < 2:
                time.sleep(delay)
                continue
            break

    for attempt in range(3):
        try:
            fallback = client.chat.completions.create(
                model=model,
                messages=messages,
            )
            text = fallback.choices[0].message.content
            return _parse_json_fallback(text, response_model)
        except Exception as exc:
            delay = _retry_delay_seconds(exc, attempt)
            if delay is not None and attempt < 2:
                time.sleep(delay)
                continue
            raise RuntimeError(f"Failed to parse JSON fallback response: {exc}") from exc
