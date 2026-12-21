from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "韧性云图 API"
    api_prefix: str = "/api"
    database_url: str = "postgresql+asyncpg://resilience:resilience-dev@localhost:5432/resilience_atlas"
    jwt_secret: str = "development-only-secret-change-me"
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 60 * 24
    s3_endpoint: str = "http://localhost:9000"
    s3_public_endpoint: str = "http://localhost:9000"
    s3_access_key: str = "resilience"
    s3_secret_key: str = "resilience-dev"
    s3_bucket: str = "datasets"
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:8080"]
    max_upload_mb: int = 1024
    max_document_mb: int = 100
    ingest_workers: int = Field(default=2, ge=0, le=8)
    raster_preview_max_dimension: int = 2048
    platform_admin_username: str = ""

    # Unified LLM configuration (standard /chat/completions HTTP protocol: DeepSeek, SiliconFlow, DashScope, Ollama, vLLM, etc.)
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_timeout_seconds: int = 120

    # Optional Embedding API configuration (graceful lexical fallback when unset)
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-m3"
    embedding_dimensions: int = 1024

    # Optional Rerank API configuration (standard /rerank HTTP protocol: SiliconFlow / BGE-Reranker / Jina / Cohere; falls back to built-in academic reranker)
    rerank_base_url: str = ""
    rerank_api_key: str = ""
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_timeout_seconds: int = 20

    # Optional External High-Precision Document Parser Gateway (`builtin` | `mineru` | `docling`)
    doc_parser_provider: str = "builtin"
    doc_parser_base_url: str = ""
    doc_parser_api_key: str = ""
    doc_parser_timeout_seconds: int = 180

    # Optional Plan A: Cloud Formula/Layout-to-LaTeX API (multimodal VLM over standard /chat/completions image input, e.g. Qwen-VL)
    # Triggered on-demand ONLY for PDF pages with dense mathematical formulas; gracefully skipped when unset.
    formula_parser_mode: str = "auto"  # auto | vlm | off
    formula_vlm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    formula_vlm_api_key: str = ""
    formula_vlm_model: str = "qwen-vl-max"
    formula_vlm_timeout_seconds: int = 60

    # Automatic local RapidOCR (100% free offline) + optional cloud VLM OCR for scanned/image-only PDFs
    # ocr_engine_mode: local (default, 100% free CPU RapidOCR) | auto (cloud VLM first, fallback local) | vlm | off
    ocr_engine_mode: str = "local"
    ocr_vlm_base_url: str = ""
    ocr_vlm_api_key: str = ""
    ocr_vlm_model: str = ""
    ocr_vlm_max_pages: int = 80
    ocr_vlm_timeout_seconds: int = 90
    ocr_vlm_concurrency: int = 2

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key.strip() and self.llm_base_url.strip())

    @property
    def embedding_configured(self) -> bool:
        return bool(self.embedding_api_key.strip() and self.embedding_base_url.strip())

    @property
    def rerank_configured(self) -> bool:
        return bool(self.rerank_api_key.strip() and self.rerank_base_url.strip())

    @property
    def external_parser_configured(self) -> bool:
        return self.doc_parser_provider.strip().lower() in {"mineru", "docling"} and bool(self.doc_parser_base_url.strip())

    @property
    def formula_parser_configured(self) -> bool:
        return (
            self.formula_parser_mode.strip().lower() != "off"
            and bool(self.formula_vlm_api_key.strip() and self.formula_vlm_base_url.strip())
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
