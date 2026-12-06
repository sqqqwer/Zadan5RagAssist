from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    source_path: Path = Path("data/raw/constitution.txt")
    revision: str = "1993-12-12 (ред. 2020)"

    chroma_path: Path = Path("data/chroma")
    chroma_collection_name: str = "constitution_e5_small_v1"

    rate_limit_per_minute: int = Field(default=60, gt=0)
    max_question_length: int = Field(default=500, gt=0)

    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_device: str = "cpu"
    reranker_model: str = "models/bge-reranker-v2-m3"
    reranker_model_device: str = "cpu"

    rewrite_enabled: bool = True
    rewrite_base_url: str = "http://localhost:8080/v1"
    rewrite_model: str = "qwen-rewrite"
    rewrite_timeout: float = Field(default=3.0, gt=0)
    rewrite_max_tokens: int = Field(default=512, ge=1)
    rewrite_max_concurrency: int = Field(default=1, ge=1)

    min_chunk_chars: int = Field(default=200, ge=1)
    max_chunk_chars: int = Field(default=900, ge=1)

    default_k: int = Field(default=5, ge=0)
    candidate_k: int = Field(default=30, ge=1)
    min_score: float = Field(default=0.8, ge=0, le=1)
    use_hybrid: bool = True

    llm_enabled: bool = False
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str = "deepseek-flash"
    llm_timeout: float = Field(default=30.0, le=120.0)
    llm_max_tokens: int = Field(default=50000, ge=1)
    llm_max_concurrency: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def check_chunk_sizes(self) -> Self:
        if self.max_chunk_chars < self.min_chunk_chars:
            raise ValueError("max_chunk_chars должен быть не меньше min_chunk_chars")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
