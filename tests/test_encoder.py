"""Tests for multimodal encoder."""

from __future__ import annotations

from omnieval.retrieval.encoder import MultimodalEncoder


class TestMultimodalEncoder:
    """Tests for MultimodalEncoder."""

    def test_fallback_text_encoding(self) -> None:
        encoder = MultimodalEncoder()
        embedding = encoder.encode_text('hello world')
        assert len(embedding) == 16
        assert all(isinstance(v, float) for v in embedding)

    def test_text_encoding_consistent(self) -> None:
        encoder = MultimodalEncoder()
        e1 = encoder.encode_text('test')
        e2 = encoder.encode_text('test')
        assert e1 == e2

    def test_text_encoding_different(self) -> None:
        encoder = MultimodalEncoder()
        e1 = encoder.encode_text('apple')
        e2 = encoder.encode_text('banana')
        assert e1 != e2

    def test_compute_similarity_identical(self) -> None:
        encoder = MultimodalEncoder()
        emb = [1.0, 0.0, 0.0, 0.0]
        sim = encoder.compute_similarity(emb, emb)
        assert abs(sim - 1.0) < 0.01

    def test_compute_similarity_orthogonal(self) -> None:
        encoder = MultimodalEncoder()
        e1 = [1.0, 0.0, 0.0, 0.0]
        e2 = [0.0, 1.0, 0.0, 0.0]
        sim = encoder.compute_similarity(e1, e2)
        assert abs(sim) < 0.01

    def test_encode_texts_batch(self) -> None:
        encoder = MultimodalEncoder()
        embeddings = encoder.encode_texts(['hello', 'world'])
        assert len(embeddings) == 2
