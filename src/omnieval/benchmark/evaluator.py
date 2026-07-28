"""Evaluation orchestrator for multimodal models."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omnieval.benchmark.metrics import (
    compute_caption_bleu,
    compute_caption_rouge,
    compute_retrieval_recall_at_k,
    compute_vqa_accuracy,
)
from omnieval.core.schemas import EvaluationResult, EvaluationSample
from omnieval.vlm.base import VLMClient

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkSuite:
    """A collection of benchmark tasks for evaluation.

    Attributes:
        name: Benchmark name.
        samples: List of evaluation samples.
        task_type: Type of task ('vqa', 'caption', 'retrieval', 'mixed').
    """

    name: str
    samples: list[EvaluationSample] = field(default_factory=list)
    task_type: str = 'mixed'


class MultimodalEvaluator:
    """Evaluates VLM performance on multimodal benchmarks.

    Supports VQA, image captioning, and mixed evaluation tasks.
    Generates structured evaluation reports with metrics.
    """

    def __init__(self, vlm_client: VLMClient) -> None:
        """Initialize the evaluator.

        Args:
            vlm_client: VLM client to evaluate.
        """
        self._vlm = vlm_client

    def evaluate_vqa(
        self,
        samples: list[EvaluationSample],
        exact_match: bool = True,
    ) -> EvaluationResult:
        """Evaluate VQA accuracy on a set of samples.

        Args:
            samples: List of VQA evaluation samples.
            exact_match: Whether to use exact matching.

        Returns:
            EvaluationResult with VQA scores.
        """
        scores: list[float] = []
        per_sample: list[dict[str, Any]] = []

        for i, sample in enumerate(samples):
            try:
                response = self._vlm.answer_question(sample.question, sample.image_path)
                predicted = response.content
                score = compute_vqa_accuracy(predicted, sample.ground_truth, exact_match)
                scores.append(score)

                per_sample.append({
                    'index': i,
                    'question': sample.question,
                    'predicted': predicted,
                    'ground_truth': sample.ground_truth,
                    'score': score,
                })
            except Exception as e:
                logger.exception('VQA evaluation failed for sample %d', i)
                per_sample.append({
                    'index': i,
                    'question': sample.question,
                    'error': str(e),
                    'score': 0.0,
                })

        avg_score = sum(scores) / len(scores) if scores else 0.0
        return EvaluationResult(
            overall_score=avg_score,
            metric_scores={'vqa_accuracy': avg_score},
            per_sample=per_sample,
            num_samples=len(samples),
            model=self._vlm.__class__.__name__,
        )

    def evaluate_caption(
        self,
        samples: list[EvaluationSample],
    ) -> EvaluationResult:
        """Evaluate image captioning quality.

        Args:
            samples: List of caption evaluation samples.
                Image path in image_path, reference caption in ground_truth.

        Returns:
            EvaluationResult with caption metrics.
        """
        bleu_scores: list[float] = []
        rouge_scores: list[float] = []
        per_sample: list[dict[str, Any]] = []

        for i, sample in enumerate(samples):
            try:
                response = self._vlm.describe(sample.image_path)
                predicted = response.content

                bleu = compute_caption_bleu(predicted, sample.ground_truth)
                rouge = compute_caption_rouge(predicted, sample.ground_truth)

                bleu_scores.append(bleu['bleu'])
                rouge_scores.append(rouge['f1'])

                per_sample.append({
                    'index': i,
                    'predicted': predicted[:200],
                    'ground_truth': sample.ground_truth,
                    'bleu': bleu['bleu'],
                    'rouge_l': rouge['f1'],
                })
            except Exception as e:
                logger.exception('Caption evaluation failed for sample %d', i)
                per_sample.append({
                    'index': i,
                    'error': str(e),
                    'bleu': 0.0,
                    'rouge_l': 0.0,
                })

        avg_bleu = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0
        avg_rouge = sum(rouge_scores) / len(rouge_scores) if rouge_scores else 0.0

        return EvaluationResult(
            overall_score=(avg_bleu + avg_rouge) / 2,
            metric_scores={
                'caption_bleu': avg_bleu,
                'caption_rouge_l': avg_rouge,
            },
            per_sample=per_sample,
            num_samples=len(samples),
            model=self._vlm.__class__.__name__,
        )

    def evaluate_benchmark(self, benchmark: BenchmarkSuite) -> EvaluationResult:
        """Run evaluation on a full benchmark suite.

        Args:
            benchmark: Benchmark suite to evaluate.

        Returns:
            EvaluationResult.
        """
        logger.info('Evaluating benchmark: %s (%d samples)', benchmark.name, len(benchmark.samples))

        task = benchmark.task_type
        if task == 'vqa':
            return self.evaluate_vqa(benchmark.samples)
        elif task == 'caption':
            return self.evaluate_caption(benchmark.samples)
        else:
            # Mixed: auto-detect by checking ground_truth length
            vqa_samples = [s for s in benchmark.samples if len(s.ground_truth) < 100]
            cap_samples = [s for s in benchmark.samples if len(s.ground_truth) >= 100]

            results: list[EvaluationResult] = []
            if vqa_samples:
                results.append(self.evaluate_vqa(vqa_samples))
            if cap_samples:
                results.append(self.evaluate_caption(cap_samples))

            if not results:
                return EvaluationResult(num_samples=0)

            # Merge results
            merged = EvaluationResult(
                model=self._vlm.__class__.__name__,
                num_samples=len(benchmark.samples),
            )
            all_scores: dict[str, list[float]] = {}
            for r in results:
                merged.per_sample.extend(r.per_sample)
                for metric, score in r.metric_scores.items():
                    all_scores.setdefault(metric, []).append(score)

            merged.metric_scores = {k: sum(v) / len(v) for k, v in all_scores.items()}
            merged.overall_score = (
                sum(merged.metric_scores.values()) / len(merged.metric_scores)
                if merged.metric_scores
                else 0.0
            )
            return merged

    def report(self, result: EvaluationResult) -> str:
        """Generate a human-readable evaluation report.

        Args:
            result: Evaluation result.

        Returns:
            Formatted report string.
        """
        lines = [
            '=' * 60,
            f'  OmniEval 评估报告',
            f'  模型: {result.model}',
            f'  样本数: {result.num_samples}',
            '=' * 60,
        ]

        for metric, score in result.metric_scores.items():
            bar = '█' * int(score * 20) + '░' * (20 - int(score * 20))
            lines.append(f'  {metric:<20s} {bar} {score:.4f}')

        lines.append(f'  {"OVERALL":<20s} {"=" * 20} {result.overall_score:.4f}')
        lines.append('=' * 60)

        return '\n'.join(lines)
