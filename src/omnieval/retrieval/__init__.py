"""Multimodal retrieval module with CLIP-based image-text search."""

from omnieval.retrieval.encoder import MultimodalEncoder
from omnieval.retrieval.retriever import (
    ImageTextRetriever,
    RetrievalIndex,
)

__all__ = [
    'MultimodalEncoder',
    'ImageTextRetriever',
    'RetrievalIndex',
]
