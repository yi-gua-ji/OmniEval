"""Multimodal encoder for image and text embedding.

Provides a unified interface for CLIP-based models that encode
both images and text into a shared embedding space for
multimodal retrieval and comparison.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


class MultimodalEncoder:
    """Encodes images and text into a shared embedding space.

    Uses CLIP or similar multimodal models to create aligned
    image-text embeddings for retrieval and similarity tasks.
    Falls back to simple feature-based embeddings when
    model is not available.
    """

    def __init__(self, model_name: str = 'BAAI/bge-visualized-vl') -> None:
        """Initialize the multimodal encoder.

        Args:
            model_name: Model name for multimodal embeddings.
                Supports sentence-transformers CLIP models and
                BGE multimodal models.
        """
        self._model_name = model_name
        self._model: Any = None
        self._dimension: int = 0

    def _load_model(self) -> Any:
        """Lazy-load the embedding model."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
            self._dimension = self._model.get_sentence_embedding_dimension()
            logger.info(
                'Loaded multimodal model: %s (dim=%d)',
                self._model_name,
                self._dimension,
            )
        except (ImportError, OSError):
            logger.warning(
                'Could not load multimodal model %s, using fallback features',
                self._model_name,
            )
            self._model = None
            self._dimension = 512

        return self._model

    def encode_image(self, image_path: str) -> list[float]:
        """Encode an image into an embedding vector.

        Args:
            image_path: Path to the image file.

        Returns:
            Embedding vector as list of floats.
        """
        model = self._load_model()
        if model is not None:
            try:
                from PIL import Image
                image = Image.open(image_path).convert('RGB')
                embedding = model.encode(image, normalize_embeddings=True)
                return embedding.tolist()
            except Exception:
                logger.exception('Image encoding failed for %s', image_path)

        return self._fallback_image_features(image_path)

    def encode_text(self, text: str) -> list[float]:
        """Encode text into an embedding vector.

        Args:
            text: Input text.

        Returns:
            Embedding vector as list of floats.
        """
        model = self._load_model()
        if model is not None:
            try:
                embedding = model.encode(text, normalize_embeddings=True)
                return embedding.tolist()
            except Exception:
                logger.exception('Text encoding failed')

        return self._fallback_text_features(text)

    def encode_images(self, image_paths: list[str]) -> list[list[float]]:
        """Batch encode multiple images.

        Args:
            image_paths: List of image paths.

        Returns:
            List of embedding vectors.
        """
        return [self.encode_image(p) for p in image_paths]

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        """Batch encode multiple texts.

        Args:
            texts: List of text strings.

        Returns:
            List of embedding vectors.
        """
        model = self._load_model()
        if model is not None:
            try:
                embeddings = model.encode(texts, normalize_embeddings=True)
                return [emb.tolist() for emb in embeddings]
            except Exception:
                logger.exception('Batch text encoding failed')

        return [self._fallback_text_features(t) for t in texts]

    def compute_similarity(
        self,
        embedding_a: list[float],
        embedding_b: list[float],
    ) -> float:
        """Compute cosine similarity between two embeddings.

        Args:
            embedding_a: First embedding vector.
            embedding_b: Second embedding vector.

        Returns:
            Cosine similarity score in [0, 1].
        """
        a = np.array(embedding_a, dtype=np.float32)
        b = np.array(embedding_b, dtype=np.float32)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        if self._dimension == 0:
            self._load_model()
        return self._dimension

    @staticmethod
    def _fallback_image_features(image_path: str) -> list[float]:
        """Extract simple color histogram features as fallback embedding."""
        try:
            from PIL import Image
            image = Image.open(image_path).convert('RGB')
            img_array = np.array(image.resize((32, 32)))

            # Color histogram (RGB each 8 bins)
            features: list[float] = []
            for channel in range(3):
                hist, _ = np.histogram(
                    img_array[:, :, channel].flatten(),
                    bins=8,
                    range=(0, 256),
                )
                features.extend(hist.tolist())

            # Normalize
            features = np.array(features, dtype=np.float32)
            norm = np.linalg.norm(features)
            if norm > 0:
                features = features / norm
            return features.tolist()
        except Exception:
            return [0.0] * 24

    @staticmethod
    def _fallback_text_features(text: str) -> list[float]:
        """Simple bag-of-words feature as fallback text embedding."""
        import hashlib

        # Create a deterministic pseudo-embedding from text hash
        features = []
        for i in range(16):
            h = hashlib.md5(f'{text}{i}'.encode()).digest()
            val = int.from_bytes(h[:4], 'big') / 2**32
            features.append(val * 2 - 1)

        features = np.array(features, dtype=np.float32)
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        return features.tolist()
