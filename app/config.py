from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "papertrail"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "papertrail_chunks"
    redis_url: str = "redis://redis:6379"
    paper_storage_dir: Path = Path("data/papers")

    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    dense_dimensions: int = 384

    chunk_target_words: int = 300
    chunk_overlap_words: int = 38
    arxiv_min_interval_seconds: float = 3.0
    low_text_threshold: int = 100

    ollama_url: str = "http://ollama:11434"
    ollama_model: str = "qwen3.5:4b"
    ollama_timeout_seconds: float = 120.0
    ollama_retries: int = 2
    ollama_max_tokens: int = 256
    ollama_temperature: float = 0.1

