"""Abstract interface for Vision-Language Models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from omnieval.core.schemas import MultimodalInput, VLMResponse


class VLMClient(ABC):
    """Abstract base class for Vision-Language Model clients.

    Provides a unified interface for interacting with different VLM backends,
    supporting multimodal inputs with images and text.
    """

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> VLMResponse:
        """Send a multimodal chat request.

        Messages follow OpenAI's multimodal format with support for
        text content and image_url content parts.

        Args:
            messages: List of message dicts with 'role' and 'content'.
                Content can include image_url parts.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens.
            **kwargs: Additional parameters.

        Returns:
            VLMResponse.
        """
        ...

    @abstractmethod
    def ask(
        self,
        question: str,
        image_path: str | None = None,
        **kwargs: Any,
    ) -> VLMResponse:
        """Convenience: ask a question with an optional image.

        Args:
            question: Text question.
            image_path: Optional path to an image file.
            **kwargs: Additional parameters.

        Returns:
            VLMResponse.
        """
        ...

    @abstractmethod
    def describe(self, image_path: str, **kwargs: Any) -> VLMResponse:
        """Generate a detailed description of an image.

        Args:
            image_path: Path to the image.
            **kwargs: Additional parameters.

        Returns:
            VLMResponse with caption.
        """
        ...

    @abstractmethod
    def answer_question(
        self,
        question: str,
        image_path: str,
        **kwargs: Any,
    ) -> VLMResponse:
        """Answer a question about an image (VQA).

        Args:
            question: Question about the image.
            image_path: Path to the image.
            **kwargs: Additional parameters.

        Returns:
            VLMResponse with answer.
        """
        ...
