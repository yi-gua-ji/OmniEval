"""Core data structures for multimodal processing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ImageData:
    """Represents an image with metadata.

    Attributes:
        path: File path or URL.
        width: Image width in pixels.
        height: Image height in pixels.
        format: Image format (JPEG, PNG, etc.).
        size_bytes: File size.
        caption: Auto-generated or provided caption.
        embedding: CLIP or other embedding vector.
    """

    path: str
    width: int = 0
    height: int = 0
    format: str = ''
    size_bytes: int = 0
    caption: str = ''
    embedding: list[float] | None = None

    @property
    def aspect_ratio(self) -> float:
        """Compute the aspect ratio."""
        if self.height == 0:
            return 1.0
        return self.width / self.height

    @property
    def resolution(self) -> str:
        """Return resolution as string."""
        return f'{self.width}x{self.height}'


@dataclass
class MultimodalInput:
    """A multimodal input combining text and optional images.

    Attributes:
        text: Text prompt or question.
        images: List of image paths or URLs.
    """

    text: str
    images: list[str] = field(default_factory=list)


@dataclass
class VLMResponse:
    """Response from a VLM call.

    Attributes:
        content: Generated text response.
        model: Model identifier.
        usage: Token usage.
        finish_reason: Why generation stopped.
        raw: Raw response data.
    """

    content: str
    model: str = ''
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str = ''
    raw: dict[str, Any] | None = None


@dataclass
class EvaluationSample:
    """A single evaluation sample for multimodal tasks.

    Attributes:
        question: The question or prompt.
        image_path: Path to the image.
        ground_truth: Expected answer.
        task: Task type ('vqa', 'caption', 'retrieval', 'reasoning').
    """

    question: str
    image_path: str
    ground_truth: str = ''
    task: str = 'vqa'


@dataclass
class EvaluationResult:
    """Aggregated evaluation results.

    Attributes:
        overall_score: Aggregate score across all metrics.
        metric_scores: Per-metric scores.
        per_sample: Per-sample breakdown.
        num_samples: Number of evaluated samples.
        model: Model that was evaluated.
    """

    overall_score: float = 0.0
    metric_scores: dict[str, float] = field(default_factory=dict)
    per_sample: list[dict[str, Any]] = field(default_factory=list)
    num_samples: int = 0
    model: str = ''


@dataclass
class RetrievalResult:
    """Result of a multimodal retrieval operation.

    Attributes:
        query: The text query used.
        results: List of (image_path, score) tuples.
        query_embedding: The query embedding vector.
        num_results: Number of results returned.
    """

    query: str
    results: list[tuple[str, float]]
    query_embedding: list[float] | None = None
    num_results: int = 0
