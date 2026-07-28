"""Multimodal retrieval: search images by text description.

Implements a complete image-text retrieval pipeline using
CLIP-style embeddings for cross-modal search.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from omnieval.retrieval.encoder import MultimodalEncoder

logger = logging.getLogger(__name__)


@dataclass
class IndexEntry:
    """A single entry in the retrieval index.

    Attributes:
        image_path: Path to the image.
        embedding: Pre-computed embedding vector.
        caption: Optional caption text.
        metadata: Additional metadata.
    """

    image_path: str
    embedding: list[float]
    caption: str = ''
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalIndex:
    """In-memory index for multimodal retrieval.

    Stores image embeddings and supports text-to-image search
    via cross-modal similarity.
    """

    entries: list[IndexEntry] = field(default_factory=list)
    dimension: int = 0

    def add_entry(self, entry: IndexEntry) -> None:
        """Add an entry to the index."""
        self.entries.append(entry)
        if self.dimension == 0:
            self.dimension = len(entry.embedding)

    def add_entries(self, entries: list[IndexEntry]) -> None:
        """Add multiple entries."""
        self.entries.extend(entries)
        if self.dimension == 0 and entries:
            self.dimension = len(entries[0].embedding)

    def __len__(self) -> int:
        return len(self.entries)

    def save(self, path: str) -> None:
        """Save the index to a JSON file."""
        data = {
            'dimension': self.dimension,
            'entries': [
                {
                    'image_path': e.image_path,
                    'embedding': e.embedding,
                    'caption': e.caption,
                    'metadata': e.metadata,
                }
                for e in self.entries
            ],
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, path: str) -> RetrievalIndex:
        """Load an index from a JSON file."""
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        index = cls(dimension=data.get('dimension', 0))
        for entry_data in data['entries']:
            index.add_entry(IndexEntry(**entry_data))
        return index


class ImageTextRetriever:
    """Cross-modal image-text retriever.

    Given a text query, finds the most semantically similar images
    using CLIP-style multimodal embeddings.
    """

    def __init__(self, encoder: MultimodalEncoder) -> None:
        """Initialize the retriever.

        Args:
            encoder: Multimodal encoder for images and text.
        """
        self._encoder = encoder
        self._index = RetrievalIndex()

    def index_image(self, image_path: str, caption: str = '', metadata: dict[str, Any] | None = None) -> None:
        """Index a single image.

        Args:
            image_path: Path to the image.
            caption: Optional caption.
            metadata: Optional metadata.
        """
        embedding = self._encoder.encode_image(image_path)
        entry = IndexEntry(
            image_path=image_path,
            embedding=embedding,
            caption=caption,
            metadata=metadata or {},
        )
        self._index.add_entry(entry)
        logger.debug('Indexed: %s (dim=%d)', image_path, len(embedding))

    def index_directory(
        self,
        directory: str,
        extensions: tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.webp'),
    ) -> int:
        """Index all images in a directory.

        Args:
            directory: Directory path.
            extensions: Allowed image extensions.

        Returns:
            Number of indexed images.
        """
        from PIL import Image

        path = Path(directory)
        if not path.is_dir():
            raise NotADirectoryError(f'Not a directory: {directory}')

        count = 0
        for ext in extensions:
            for img_path in sorted(path.rglob(f'*{ext}')):
                try:
                    # Verify it's a valid image
                    Image.open(img_path).verify()
                    self.index_image(str(img_path))
                    count += 1
                except Exception:
                    logger.warning('Skipping invalid image: %s', img_path)

        logger.info('Indexed %d images from %s', count, directory)
        return count

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Search for images matching a text query.

        Args:
            query: Text description to search for.
            top_k: Number of results.

        Returns:
            List of (image_path, similarity_score) tuples.
        """
        if not self._index.entries:
            logger.warning('Index is empty. Index images before searching.')
            return []

        query_embedding = self._encoder.encode_text(query)
        query_np = np.array(query_embedding, dtype=np.float32)

        scores: list[tuple[int, float]] = []
        for idx, entry in enumerate(self._index.entries):
            entry_np = np.array(entry.embedding, dtype=np.float32)
            sim = float(np.dot(query_np, entry_np))
            scores.append((idx, sim))

        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        top_k = min(top_k, len(scores))

        results: list[tuple[str, float]] = []
        for idx, score in scores[:top_k]:
            results.append((self._index.entries[idx].image_path, score))

        return results

    def search_with_scores(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Search with detailed result information.

        Args:
            query: Text query.
            top_k: Number of results.

        Returns:
            List of dicts with path, score, caption, metadata.
        """
        results = self.search(query, top_k=top_k)
        detailed: list[dict[str, Any]] = []
        for path, score in results:
            # Find matching entry
            for entry in self._index.entries:
                if entry.image_path == path:
                    detailed.append({
                        'path': path,
                        'score': score,
                        'caption': entry.caption,
                        'metadata': entry.metadata,
                    })
                    break
        return detailed

    @property
    def index(self) -> RetrievalIndex:
        return self._index

    @property
    def index_size(self) -> int:
        return len(self._index)
