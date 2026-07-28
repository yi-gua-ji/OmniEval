"""Tests for VLM clients."""

from __future__ import annotations

from omnieval.vlm.clients import DummyVLMClient


class TestDummyVLMClient:
    """Tests for DummyVLMClient."""

    def test_ask_returns_response(self) -> None:
        client = DummyVLMClient()
        response = client.ask('What is in this image?', 'test.jpg')
        assert 'Simulated' in response.content
        assert response.model == 'dummy-vlm'

    def test_describe_returns_description(self) -> None:
        client = DummyVLMClient()
        response = client.describe('test.jpg')
        assert 'simulated description' in response.content.lower()

    def test_answer_question_returns_answer(self) -> None:
        client = DummyVLMClient()
        response = client.answer_question('Is there a cat?', 'test.jpg')
        assert 'simulated' in response.content.lower()
