"""Visual Chain-of-Thought reasoning for multimodal understanding.

Implements structured step-by-step visual reasoning where the model
decomposes visual understanding into sequential stages:
1. Global scene understanding
2. Object detection and identification
3. Spatial relationship analysis
4. Attribute recognition
5. Final inference
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from omnieval.core.schemas import VLMResponse
from omnieval.vlm.base import VLMClient

logger = logging.getLogger(__name__)


@dataclass
class CoTStep:
    """A single step in the chain-of-thought reasoning process.

    Attributes:
        stage: Name of the reasoning stage.
        prompt: The prompt used for this step.
        response: The VLM response.
        findings: Key findings extracted from the response.
    """

    stage: str
    prompt: str
    response: str
    findings: list[str] = field(default_factory=list)


@dataclass
class ReasoningTrace:
    """Complete reasoning trace from the CoT process.

    Attributes:
        question: The original question.
        steps: List of reasoning steps.
        final_answer: The final answer.
        model: Model used.
    """

    question: str
    steps: list[CoTStep] = field(default_factory=list)
    final_answer: str = ''
    model: str = ''

    def to_dict(self) -> dict[str, Any]:
        return {
            'question': self.question,
            'steps': [
                {
                    'stage': s.stage,
                    'prompt': s.prompt,
                    'response': s.response[:200],
                    'findings': s.findings,
                }
                for s in self.steps
            ],
            'final_answer': self.final_answer,
        }


COT_SYSTEM_PROMPT = """You are a visual reasoning assistant that thinks step by step.
Analyze images systematically by following these stages:

1. **Scene**: Describe the overall scene, setting, and context.
2. **Objects**: Identify all visible objects, people, and elements.
3. **Spatial**: Analyze spatial relationships and layout.
4. **Attributes**: Note colors, textures, text, and other details.
5. **Inference**: Based on the above, answer the question.

Be thorough at each stage. Your final answer should be well-reasoned."""


class VisualCoTReasoner:
    """Performs structured chain-of-thought reasoning on visual inputs.

    Breaks down visual understanding into sequential stages for
    more accurate and interpretable multimodal reasoning.
    """

    REASONING_STAGES = [
        ('scene', 'Describe the overall scene, setting, environment, and context of this image. What kind of location or situation is shown?'),
        ('objects', 'List and describe all visible objects, people, animals, or elements in the image. Be comprehensive.'),
        ('spatial', 'Analyze the spatial layout: positions, arrangements, relationships between objects, foreground vs background.'),
        ('attributes', 'Note colors, textures, lighting, text content, symbols, and any other specific attributes visible.'),
    ]

    def __init__(self, vlm_client: VLMClient) -> None:
        """Initialize the CoT reasoner.

        Args:
            vlm_client: VLM client for visual reasoning.
        """
        self._vlm = vlm_client

    def reason(self, question: str, image_path: str) -> ReasoningTrace:
        """Run the full chain-of-thought reasoning process.

        Args:
            question: The question to answer about the image.
            image_path: Path to the image.

        Returns:
            ReasoningTrace with all steps and final answer.
        """
        trace = ReasoningTrace(question=question, model=self._vlm.__class__.__name__)

        # Step 1-4: Sequential visual analysis
        accumulated_context = ''

        for stage_name, stage_prompt in self.REASONING_STAGES:
            full_prompt = (
                f'{stage_prompt}\n\n'
                f'Previous analysis:\n{accumulated_context}\n'
                if accumulated_context else stage_prompt
            )

            try:
                messages = [
                    {'role': 'system', 'content': COT_SYSTEM_PROMPT},
                    self._build_multimodal_message(full_prompt, image_path),
                ]
                response = self._vlm.chat(messages)
            except Exception:
                logger.exception('CoT stage %s failed', stage_name)
                continue

            step = CoTStep(
                stage=stage_name,
                prompt=stage_prompt,
                response=response.content,
                findings=self._extract_findings(response.content),
            )
            trace.steps.append(step)
            accumulated_context += f'\n[{stage_name.upper()}]\n{response.content}\n'

        # Step 5: Final inference
        final_prompt = (
            f'Based on the complete analysis above, answer this question about the image:\n\n'
            f'Question: {question}\n\n'
            f'Analysis summary:\n{accumulated_context}\n\n'
            f'Provide a clear, concise answer based only on what you observed in the image.'
        )

        try:
            final_messages = [
                {'role': 'system', 'content': COT_SYSTEM_PROMPT},
                self._build_multimodal_message(final_prompt, image_path),
            ]
            final_response = self._vlm.chat(final_messages)
            trace.final_answer = final_response.content
        except Exception:
            logger.exception('Final CoT inference failed')
            trace.final_answer = 'Reasoning completed but failed to generate final answer.'

        return trace

    def reason_quick(self, question: str, image_path: str) -> ReasoningTrace:
        """Faster reasoning with a single combined prompt.

        Uses a single prompt that asks the VLM to think step by step,
        instead of multiple sequential calls.

        Args:
            question: Question about the image.
            image_path: Path to the image.

        Returns:
            ReasoningTrace with single combined step.
        """
        trace = ReasoningTrace(question=question, model=self._vlm.__class__.__name__)

        combined_prompt = (
            f'Answer this question about the image step by step:\n\n'
            f'Question: {question}\n\n'
            f'Please structure your reasoning as:\n'
            f'1. Scene: Describe the overall scene\n'
            f'2. Objects: What objects/elements are visible?\n'
            f'3. Analysis: How do the visual elements relate to the question?\n'
            f'4. Answer: Your final, concise answer.'
        )

        try:
            messages = [
                {'role': 'system', 'content': COT_SYSTEM_PROMPT},
                self._build_multimodal_message(combined_prompt, image_path),
            ]
            response = self._vlm.chat(messages)

            trace.steps.append(
                CoTStep(
                    stage='combined',
                    prompt=combined_prompt,
                    response=response.content,
                )
            )
            trace.final_answer = response.content
        except Exception:
            logger.exception('Quick CoT failed')

        return trace

    @staticmethod
    def _extract_findings(text: str) -> list[str]:
        """Extract key findings from a reasoning response."""
        lines = text.strip().split('\n')
        findings = []
        for line in lines:
            line = line.strip()
            if line and not line.startswith(('#', '//')):
                if len(line) > 20:
                    findings.append(line[:150])
        return findings[:5]

    @staticmethod
    def _build_multimodal_message(text: str, image_path: str) -> dict[str, Any]:
        """Build a multimodal message with image."""
        import base64
        from pathlib import Path

        p = Path(image_path)
        with open(p, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode('utf-8')

        return {
            'role': 'user',
            'content': [
                {'type': 'text', 'text': text},
                {
                    'type': 'image_url',
                    'image_url': {
                        'url': f'data:image/png;base64,{b64}',
                        'detail': 'high',
                    },
                },
            ],
        }
