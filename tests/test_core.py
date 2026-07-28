"""Tests for core data structures and image processing."""

from __future__ import annotations

from omnieval.core.schemas import ImageData, MultimodalInput, VLMResponse, EvaluationSample


class TestImageData:
    """Tests for ImageData."""

    def test_aspect_ratio(self) -> None:
        img = ImageData(path='test.jpg', width=1600, height=900)
        assert img.aspect_ratio == 16 / 9

    def test_resolution(self) -> None:
        img = ImageData(path='test.jpg', width=1920, height=1080)
        assert img.resolution == '1920x1080'


class TestMultimodalInput:
    """Tests for MultimodalInput."""

    def test_default_no_images(self) -> None:
        inp = MultimodalInput(text='hello')
        assert inp.images == []


class TestVLMResponse:
    """Tests for VLMResponse."""

    def test_default_values(self) -> None:
        resp = VLMResponse(content='answer')
        assert resp.finish_reason == ''


class TestEvaluationSample:
    """Tests for EvaluationSample."""

    def test_default_task(self) -> None:
        sample = EvaluationSample(question='q', image_path='img.jpg')
        assert sample.task == 'vqa'
