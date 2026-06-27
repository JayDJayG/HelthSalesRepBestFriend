"""Configuration management using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # DeepSeek Configuration
    deepseek_api_key: str = Field(description="DeepSeek API key")
    deepseek_model: str = Field(
        default="deepseek-chat",
        description="DeepSeek model to use (deepseek-chat supports tool calling)",
    )
    deepseek_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Temperature for response generation (0 for deterministic)",
    )
    deepseek_max_tokens: int | None = Field(
        default=None,
        description="Maximum tokens in response",
    )

    # LangSmith Tracing (optional)
    langsmith_tracing: bool = Field(
        default=False,
        description="Enable LangSmith tracing",
    )
    langsmith_api_key: str | None = Field(
        default=None,
        description="LangSmith API key for tracing",
    )

    # Vector Store Configuration
    chroma_persist_directory: Path = Field(
        default=Path("./data/chroma_db"),
        description="Directory to persist ChromaDB data",
    )
    chroma_collection_name: str = Field(
        default="medical_device_docs",
        description="ChromaDB collection name",
    )

    # Document Configuration
    documents_directory: Path = Field(
        default=Path("./data/documents"),
        description="Directory containing source documents",
    )

    # RAG Configuration
    chunk_size: int = Field(
        default=1000,
        description="Size of text chunks for vectorization (fallback splitter)",
    )
    chunk_overlap: int = Field(
        default=200,
        description="Overlap between consecutive chunks (fallback splitter)",
    )
    retrieval_k: int = Field(
        default=5,
        description="Number of documents to retrieve",
    )

    # Semantic Chunking Configuration
    semantic_chunking_enabled: bool = Field(
        default=True,
        description="Use embedding-based semantic chunking instead of fixed-size splitting",
    )
    semantic_breakpoint_threshold_type: Literal[
        "percentile", "standard_deviation", "interquartile"
    ] = Field(
        default="percentile",
        description="SemanticChunker breakpoint type: percentile|standard_deviation|interquartile",
    )
    semantic_breakpoint_threshold_amount: float = Field(
        default=95.0,
        description="SemanticChunker breakpoint threshold amount",
    )
    min_chunk_size: int = Field(
        default=200,
        description="Minimum chunk size in characters; smaller chunks are merged with neighbors",
    )
    max_chunk_size: int = Field(
        default=2000,
        description="Maximum chunk size in characters; larger chunks are hard-split",
    )

    # Ingestion Manifest
    ingestion_manifest_path: Path = Field(
        default=Path("./data/ingestion_manifest.json"),
        description="Path to the incremental-ingestion manifest file",
    )

    # Retrieval / Agent Loop Configuration
    retrieval_score_threshold: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="Minimum relevance score for a retrieved chunk to be used",
    )
    max_retrieval_attempts: int = Field(
        default=3,
        description="Maximum retrieve/grade/rewrite loop iterations before giving up",
    )
    max_reflection_attempts: int = Field(
        default=2,
        description="Maximum generate/reflect loop iterations before shipping with a caveat",
    )
    graph_recursion_limit: int = Field(
        default=25,
        description="LangGraph recursion limit for a single invocation",
    )

    # Agent Memory Configuration
    memory_enabled: bool = Field(
        default=True,
        description="Enable persistent short-term + episodic/semantic memory",
    )
    memory_backend: Literal["sqlite", "memory"] = Field(
        default="sqlite",
        description="Memory backend: sqlite|memory",
    )
    memory_recall_k: int = Field(
        default=4,
        description="Number of episodic memories to recall per turn",
    )
    memory_db_path: Path = Field(
        default=Path("./data/agent_memory.sqlite"),
        description="Path to the SQLite database used for checkpointing and memory",
    )

    # MCP Server Configuration
    mcp_transport: Literal["stdio", "http"] = Field(
        default="stdio",
        description="MCP server transport: stdio|http",
    )
    mcp_http_port: int = Field(
        default=8000,
        description="Port for the MCP HTTP transport",
    )

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be < chunk_size")
        if self.min_chunk_size >= self.max_chunk_size:
            raise ValueError("min_chunk_size must be < max_chunk_size")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get the application settings singleton (cached after first call)."""
    # deepseek_api_key has no default; pydantic-settings populates it from the
    # environment / .env file at runtime, which mypy can't see statically.
    return Settings()  # type: ignore[call-arg]
