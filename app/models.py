"""Data types for the Shrew pipeline."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PipelineConfig:
    """Configuration for the pipeline."""
    vlm_url: str = "http://localhost:8000"
    vlm_model: str = ""
    low_dpi: int = 100
    high_dpi: int = 200
    accurate: bool = True
    shrew_vllm_url: Optional[str] = None
    shrew_lora_map: Optional[dict] = None
    shrew_lora_format: str = "none"
    shrew_async_stage3: bool = False
    skip_stage3: bool = False
    skip_chunking: bool = False
    section_max_tokens: int = 6000
    vlm_concurrency: int = 4
    page_range: Optional[tuple[int, int]] = None
    api_key: Optional[str] = None


@dataclass
class PipelineResult:
    """Result of the pipeline."""
    clean_markdown: str
    structured_json: dict
    processing_log: dict
    kept_pages: list = field(default_factory=list)     # names in page_store, to forget after the delivery
