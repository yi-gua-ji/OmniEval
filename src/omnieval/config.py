"""Configuration for OmniEval."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class VLMBackend(str, Enum):
    """Supported VLM backends."""

    OPENAI = 'openai'
    OPENAI_COMPATIBLE = 'openai_compatible'


class RetrievalModel(str, Enum):
    """Supported multimodal retrieval models."""

    CLIP = 'clip'
    CUSTOM = 'custom'


@dataclass
class VLMConfig:
    """Configuration for VLM clients."""

    backend: VLMBackend = VLMBackend.OPENAI
    model: str = 'gpt-4o-mini'
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.3
    max_tokens: int = 2048
    detail: str = 'auto'
    """Image detail level: 'low', 'high', or 'auto'."""


@dataclass
class RetrievalConfig:
    """Configuration for multimodal retrieval."""

    model: RetrievalModel = RetrievalModel.CLIP
    model_name: str = 'BAAI/bge-visualized-vl'
    top_k: int = 10
    similarity_threshold: float = 0.0


@dataclass
class EvaluationConfig:
    """Configuration for evaluation."""

    metrics: tuple[str, ...] = (
        'vqa_accuracy',
        'caption_bleu',
        'caption_rouge',
        'retrieval_recall',
    )
    batch_size: int = 8


@dataclass
class OmniEvalConfig:
    """Top-level configuration."""

    vlm: VLMConfig = field(default_factory=VLMConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    device: str = 'auto'
    image_cache_dir: str = './.cache/images'
    max_image_size: int = 1024
