"""Central settings. Override any of these with environment variables."""
import os

# ---- LLM backend: "ollama" (local, free, offline) or "api" (any OpenAI-compatible free tier) ----
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")

# Ollama (local)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")  # use llama3.2:3b if you have 8 GB RAM

# OpenAI-compatible free tiers (Groq, Gemini, OpenRouter ...). Check each provider's docs for
# the current base URL and free model names; these defaults are examples.
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.groq.com/openai/v1")
API_KEY = os.getenv("API_KEY", "")
API_MODEL = os.getenv("API_MODEL", "llama-3.3-70b-versatile")

# ---- Retrieval ----
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
DATA_DIR = os.getenv("DATA_DIR", "data")
DB_DIR = os.getenv("DB_DIR", "db")
DEFAULT_COLLECTION = os.getenv("COLLECTION", "docs")
