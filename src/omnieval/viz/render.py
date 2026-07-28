"""Visualization utilities for evaluation results and retrieval."""

from __future__ import annotations

from typing import Any


class ResultVisualizer:
    """Visualizes evaluation and retrieval results.

    Provides text-based and (optionally) matplotlib-based
    visualizations for multimodal evaluation reports.
    """

    @staticmethod
    def evaluation_bar(result: Any) -> str:
        """Generate a text-based evaluation bar chart."""
        lines = ['📊 评估结果']
        lines.append('=' * 50)

        if hasattr(result, 'metric_scores'):
            for metric, score in result.metric_scores.items():
                bar = '█' * int(score * 25) + '░' * (25 - int(score * 25))
                lines.append(f'  {metric:<20s} │{bar}│ {score:.4f}')

        if hasattr(result, 'overall_score'):
            total = '█' * int(result.overall_score * 25) + '░' * (25 - int(result.overall_score * 25))
            lines.append(f'  {"OVERALL":<20s} │{total}│ {result.overall_score:.4f}')

        lines.append('=' * 50)
        return '\n'.join(lines)

    @staticmethod
    def retrieval_results(results: list[tuple[str, float]], query: str) -> str:
        """Format retrieval results as a text table."""
        lines = [f'🔍 检索结果: "{query}"', '-' * 50]
        for i, (path, score) in enumerate(results, 1):
            score_bar = '█' * int(score * 20)
            lines.append(f'  #{i:<3d} {score_bar} {score:.4f}  {path}')
        lines.append('-' * 50)
        return '\n'.join(lines)

    @staticmethod
    def reasoning_trace(trace: Any) -> str:
        """Format a reasoning trace for display."""
        lines = ['🧠 推理轨迹', '=' * 50]

        if hasattr(trace, 'steps'):
            for i, step in enumerate(trace.steps):
                lines.append(f'\n  Step {i + 1}: {step.stage.upper()}')
                lines.append(f'  {"─" * 40}')
                lines.append(f'  {step.response[:300]}')
                if step.findings:
                    lines.append(f'  📌 关键发现:')
                    for f in step.findings:
                        lines.append(f'    • {f}')

        if hasattr(trace, 'final_answer') and trace.final_answer:
            lines.append(f'\n  ✅ 最终答案:')
            lines.append(f'  {trace.final_answer[:500]}')

        lines.append('=' * 50)
        return '\n'.join(lines)


def render_evaluation_chart(result: Any) -> str:
    """Render evaluation metrics as a bar chart string."""
    return ResultVisualizer.evaluation_bar(result)


def render_similarity_heatmap(
    similarities: list[list[float]],
    row_labels: list[str],
    col_labels: list[str],
) -> str:
    """Render a simple text-based similarity matrix."""
    lines = ['📊 相似度矩阵']
    lines.append('')

    # Header
    header = f'{"":>15}'
    for col in col_labels[:8]:
        header += f'{col:>10}'
    lines.append(header)

    for i, row in enumerate(row_labels[:8]):
        line = f'{row:>15}'
        for j in range(min(len(col_labels), 8)):
            val = similarities[i][j] if i < len(similarities) and j < len(similarities[i]) else 0
            bar = '█' * int(val * 10) + '░' * (10 - int(val * 10))
            line += f'{bar:>10}'
        lines.append(line)

    return '\n'.join(lines)


def render_retrieval_grid(results: list[tuple[str, float]], cols: int = 4) -> str:
    """Render retrieval results in a grid layout."""
    return ResultVisualizer.retrieval_results(results, 'query')


def render_reasoning_timeline(trace: Any) -> str:
    """Render a reasoning trace as a timeline."""
    return ResultVisualizer.reasoning_trace(trace)
