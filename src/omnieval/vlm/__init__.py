"""Vision-Language Model integration module."""

from omnieval.vlm.base import VLMClient, VLMResponse
from omnieval.vlm.clients import OpenAIVisionClient, OpenAIVisionClient

__all__ = [
    'VLMClient',
    'VLMResponse',
    'OpenAIVisionClient',
]
