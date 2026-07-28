"""Image loading, preprocessing, and analysis utilities."""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

from omnieval.core.schemas import ImageData

logger = logging.getLogger(__name__)


class ImageProcessor:
    """Image loading, preprocessing, and analysis.

    Provides utilities for loading images from paths/URLs,
    resizing, format conversion, and basic image analysis.
    """

    SUPPORTED_FORMATS = {'JPEG', 'PNG', 'WEBP', 'BMP', 'TIFF'}

    @staticmethod
    def load(path: str | Path) -> Image.Image:
        """Load an image from a file path.

        Args:
            path: Path to the image file.

        Returns:
            PIL Image object.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the format is unsupported.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f'Image not found: {path}')

        image = Image.open(p)
        if image.format not in ImageProcessor.SUPPORTED_FORMATS:
            logger.warning('Unsupported format %s, attempting to load anyway', image.format)

        return image.convert('RGB')

    @staticmethod
    def get_metadata(path: str | Path) -> ImageData:
        """Extract metadata from an image without loading full pixels.

        Args:
            path: Path to the image.

        Returns:
            ImageData with metadata fields populated.
        """
        p = Path(path)
        image = ImageProcessor.load(p)
        data = ImageData(
            path=str(p.resolve()),
            width=image.width,
            height=image.height,
            format=image.format or '',
            size_bytes=p.stat().st_size,
        )
        return data

    @staticmethod
    def resize(
        image: Image.Image,
        max_size: int = 1024,
        keep_aspect: bool = True,
    ) -> Image.Image:
        """Resize an image while optionally maintaining aspect ratio.

        Args:
            image: PIL Image to resize.
            max_size: Maximum dimension (width or height).
            keep_aspect: Whether to maintain aspect ratio.

        Returns:
            Resized PIL Image.
        """
        if keep_aspect:
            ratio = min(max_size / image.width, max_size / image.height)
            if ratio < 1.0:
                new_size = (int(image.width * ratio), int(image.height * ratio))
                return image.resize(new_size, Image.LANCZOS)
            return image
        return image.resize((max_size, max_size), Image.LANCZOS)

    @staticmethod
    def to_base64(image: Image.Image, format: str = 'PNG') -> str:
        """Convert a PIL Image to a base64 data URI.

        Args:
            image: PIL Image.
            format: Output image format.

        Returns:
            Base64-encoded data URI string.
        """
        buffer = io.BytesIO()
        image.save(buffer, format=format)
        encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
        return f'data:image/{format.lower()};base64,{encoded}'

    @staticmethod
    def to_base64_raw(image: Image.Image, format: str = 'PNG') -> str:
        """Convert to base64 without the data URI prefix.

        Args:
            image: PIL Image.
            format: Output image format.

        Returns:
            Raw base64 string.
        """
        buffer = io.BytesIO()
        image.save(buffer, format=format)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    @staticmethod
    def enhance(image: Image.Image, **kwargs: Any) -> Image.Image:
        """Apply enhancement filters to an image.

        Args:
            image: PIL Image.
            **kwargs: Enhancement parameters:
                - sharpness: float (1.0 = no change)
                - contrast: float
                - brightness: float
                - color: float

        Returns:
            Enhanced PIL Image.
        """
        img = image.copy()
        if 'sharpness' in kwargs:
            img = ImageEnhance.Sharpness(img).enhance(kwargs['sharpness'])
        if 'contrast' in kwargs:
            img = ImageEnhance.Contrast(img).enhance(kwargs['contrast'])
        if 'brightness' in kwargs:
            img = ImageEnhance.Brightness(img).enhance(kwargs['brightness'])
        if 'color' in kwargs:
            img = ImageEnhance.Color(img).enhance(kwargs['color'])
        return img

    @staticmethod
    def extract_features(image: Image.Image) -> dict[str, Any]:
        """Extract basic image features.

        Args:
            image: PIL Image.

        Returns:
            Dict with features: color_mean, color_std, edge_intensity, etc.
        """
        img_array = np.array(image)

        features: dict[str, Any] = {
            'width': image.width,
            'height': image.height,
            'channels': img_array.shape[2] if img_array.ndim == 3 else 1,
            'color_mean': img_array.mean(axis=(0, 1)).tolist(),
            'color_std': img_array.std(axis=(0, 1)).tolist(),
        }

        # Edge intensity (Laplacian variance)
        gray = image.convert('L')
        edge_img = gray.filter(ImageFilter.FIND_EDGES)
        features['edge_intensity'] = float(np.array(edge_img).std())

        # Brightness
        features['brightness'] = float(np.array(gray).mean())

        return features

    @staticmethod
    def split_grid(image: Image.Image, rows: int, cols: int) -> list[Image.Image]:
        """Split an image into a grid of sub-images.

        Args:
            image: PIL Image.
            rows: Number of rows.
            cols: Number of columns.

        Returns:
            List of sub-image PIL Images.
        """
        w, h = image.size
        grid_w, grid_h = w // cols, h // rows
        tiles: list[Image.Image] = []
        for r in range(rows):
            for c in range(cols):
                box = (c * grid_w, r * grid_h, (c + 1) * grid_w, (r + 1) * grid_h)
                tiles.append(image.crop(box))
        return tiles
