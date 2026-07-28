"""Tests for evaluation metrics."""

from __future__ import annotations

import pytest

from omnieval.benchmark.metrics import (
    compute_vqa_accuracy,
    compute_caption_bleu,
    compute_caption_rouge,
    compute_retrieval_recall_at_k,
)


class TestVQAAccuracy:
    """Tests for VQA accuracy."""

    def test_exact_match(self) -> None:
        assert compute_vqa_accuracy('yes', 'yes') == 1.0

    def test_no_match(self) -> None:
        assert compute_vqa_accuracy('yes', 'no') == 0.0

    def test_case_insensitive(self) -> None:
        assert compute_vqa_accuracy('YES', 'yes') == 1.0

    def test_multiple_answers(self) -> None:
        assert compute_vqa_accuracy('cat', ['dog', 'cat', 'bird']) == 1.0


class TestCaptionBLEU:
    """Tests for BLEU score."""

    def test_exact_match(self) -> None:
        result = compute_caption_bleu('a cat on a mat', 'a cat on a mat')
        assert result['bleu'] > 0

    def test_no_match(self) -> None:
        result = compute_caption_bleu('xyz', 'abc')
        assert result['bleu'] == 0.0


class TestCaptionROUGE:
    """Tests for ROUGE-L."""

    def test_exact_match(self) -> None:
        result = compute_caption_rouge('cat on mat', 'cat on mat')
        assert result['f1'] == pytest.approx(1.0, abs=0.01)

    def test_no_match(self) -> None:
        result = compute_caption_rouge('abc', 'xyz')
        assert result['f1'] == 0.0


class TestRetrievalRecall:
    """Tests for retrieval recall."""

    def test_all_relevant_retrieved(self) -> None:
        recall = compute_retrieval_recall_at_k(
            {'a', 'b'}, ['a', 'b', 'c', 'd'], k=4
        )
        assert recall == 1.0

    def test_partial_recall(self) -> None:
        recall = compute_retrieval_recall_at_k(
            {'a', 'b', 'c'}, ['a', 'd', 'e'], k=3
        )
        assert recall == pytest.approx(1 / 3)
