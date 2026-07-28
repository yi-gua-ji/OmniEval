"""Concrete VLM client implementations."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any

from omnieval.core.schemas import VLMResponse
from omnieval.vlm.base import VLMClient

logger = logging.getLogger(__name__)


class OpenAIVisionClient(VLMClient):
    """OpenAI Vision API client supporting GPT-4V and GPT-4o models.

    Supports image understanding via OpenAI's vision-capable models.
    Images can be provided as file paths or URLs.
    """

    def __init__(
        self,
        model: str = 'gpt-4o-mini',
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        detail: str = 'auto',
    ) -> None:
        """Initialize the OpenAI Vision client.

        Args:
            model: Vision-capable model name.
            api_key: API key (falls back to OPENAI_API_KEY).
            base_url: Custom API base URL.
            temperature: Default temperature.
            max_tokens: Default max tokens.
            detail: Image detail level ('low', 'high', 'auto').
        """
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._detail = detail
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError:
            msg = (
                'openai package is required. '
                'Install with: pip install openai'
            )
            raise ImportError(msg) from None

        kwargs: dict[str, Any] = {}
        if self._api_key:
            kwargs['api_key'] = self._api_key
        if self._base_url:
            kwargs['base_url'] = self._base_url

        self._client = OpenAI(**kwargs)
        return self._client

    def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> VLMResponse:
        """Send a multimodal chat request to OpenAI Vision API."""
        client = self._get_client()
        response = client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature if temperature is not None else self._temperature,
            max_tokens=max_tokens if max_tokens is not None else self._max_tokens,
            **kwargs,
        )

        choice = response.choices[0]
        content = choice.message.content or ''

        usage = {}
        if response.usage:
            usage = {
                'prompt_tokens': response.usage.prompt_tokens or 0,
                'completion_tokens': response.usage.completion_tokens or 0,
                'total_tokens': response.usage.total_tokens or 0,
            }

        return VLMResponse(
            content=content,
            model=getattr(response, 'model', self._model),
            usage=usage,
            finish_reason=choice.finish_reason or '',
            raw=response.model_dump() if hasattr(response, 'model_dump') else None,
        )

    def _build_multimodal_message(
        self,
        text: str,
        image_path: str | None = None,
    ) -> dict[str, Any]:
        """Build a multimodal user message with text and optional image."""
        content: list[dict[str, Any]] = [{'type': 'text', 'text': text}]

        if image_path:
            base64_image = self._image_to_base64(image_path)
            content.append({
                'type': 'image_url',
                'image_url': {
                    'url': f'data:image/png;base64,{base64_image}',
                    'detail': self._detail,
                },
            })

        return {'role': 'user', 'content': content}

    def ask(
        self,
        question: str,
        image_path: str | None = None,
        **kwargs: Any,
    ) -> VLMResponse:
        """Ask a question with optional image context."""
        messages = [
            {'role': 'system', 'content': 'You are a helpful visual understanding assistant.'},
            self._build_multimodal_message(question, image_path),
        ]
        return self.chat(messages, **kwargs)

    def describe(self, image_path: str, **kwargs: Any) -> VLMResponse:
        """Generate a detailed image description."""
        prompt = (
            'Please provide a detailed description of this image, including: '
            '1) The main subject and objects present, '
            '2) Colors, shapes, and spatial layout, '
            '3) Any text or writing visible, '
            '4) The overall scene and context.'
        )
        return self.ask(prompt, image_path, **kwargs)

    def answer_question(
        self,
        question: str,
        image_path: str,
        **kwargs: Any,
    ) -> VLMResponse:
        """Answer a question about an image (VQA)."""
        return self.ask(question, image_path, **kwargs)

    @staticmethod
    def _image_to_base64(path: str) -> str:
        """Convert an image file to base64 encoding."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f'Image not found: {path}')

        with open(p, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')


class DummyVLMClient(VLMClient):
    """Dummy VLM client for testing and demo purposes.

    Returns rule-based responses without making API calls.
    Useful for testing the framework without API keys.
    """

    def __init__(self) -> None:
        self._call_count = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> VLMResponse:
        """Return a dummy response."""
        self._call_count += 1
        return VLMResponse(
            content=(
                'This is a simulated VLM response. The image shows a scene with '
                'multiple objects including a person, a vehicle, and buildings in '
                'the background. The lighting appears to be natural daylight. '
                'Based on visual analysis, this appears to be an outdoor urban environment.'
            ),
            model='dummy-vlm',
            usage={'prompt_tokens': 100, 'completion_tokens': 50, 'total_tokens': 150},
            finish_reason='stop',
        )

    def ask(
        self,
        question: str,
        image_path: str | None = None,
        **kwargs: Any,
    ) -> VLMResponse:
        """Answer a dummy question."""
        return VLMResponse(
            content=f'Simulated answer to: "{question[:50]}" based on visual input.',
            model='dummy-vlm',
        )

    def describe(self, image_path: str, **kwargs: Any) -> VLMResponse:
        """Return a dummy description."""
        return VLMResponse(
            content=(
                f'[Simulated description of {image_path}] '
                'A photograph showing a natural landscape with mountains in the background, '
                'a clear blue sky, and green vegetation in the foreground. '
                'The composition follows the rule of thirds with the horizon line '
                'positioned in the lower third of the frame.'
            ),
            model='dummy-vlm',
        )

    def answer_question(
        self,
        question: str,
        image_path: str,
        **kwargs: Any,
    ) -> VLMResponse:
        """Answer a dummy VQA question."""
        return VLMResponse(
            content=f'Simulated answer: based on the image, the response to "{question[:50]}" is: Yes, this can be observed in the image.',
            model='dummy-vlm',
        )
