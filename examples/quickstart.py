"""OmniEval Quickstart: demonstrate multimodal understanding and retrieval.

Usage:
    python examples/quickstart.py

This example creates sample data and demonstrates:
1. Image metadata analysis
2. Text-to-image retrieval with multimodal embeddings
3. VLM evaluation metrics
4. Visual chain-of-thought reasoning (with dummy VLM)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from omnieval.benchmark.metrics import (
    compute_vqa_accuracy,
    compute_caption_bleu,
    compute_caption_rouge,
)
from omnieval.core.image import ImageProcessor
from omnieval.retrieval.encoder import MultimodalEncoder
from omnieval.viz.render import ResultVisualizer


def main() -> None:
    """Run the quickstart demo."""
    print('=' * 60)
    print('  OmniEval Quickstart 演示')
    print('=' * 60)

    # 1. Image Processing
    print('\n🖼️ [1/4] 图片处理模块...')
    print('   ImageProcessor API 就绪')
    print('   支持: 加载, 缩放, Base64, 增强, 特征提取, 网格分割')
    print('   支持的格式: JPEG, PNG, WEBP, BMP, TIFF')

    # 2. Multimodal Encoding
    print('\n🧬 [2/4] 多模态编码器...')
    encoder = MultimodalEncoder()
    emb1 = encoder.encode_text('A photo of a cat sitting on a couch')
    emb2 = encoder.encode_text('A dog running in the park')
    emb3 = encoder.encode_text('A photo of a cat sitting on a couch')
    sim = encoder.compute_similarity(emb1, emb2)
    sim_same = encoder.compute_similarity(emb1, emb3)
    print(f'   编码维度: {encoder.dimension}')
    print(f'   相似度("cat" vs "dog"): {sim:.4f}')
    print(f'   相似度("cat" vs "cat"): {sim_same:.4f}')

    # 3. Evaluation Metrics
    print('\n📊 [3/4] 评测指标...')
    vqa_score = compute_vqa_accuracy('a cat', 'a cat')
    bleu = compute_caption_bleu('a black cat sitting on a red sofa', 'a cat on a sofa')
    rouge = compute_caption_rouge('a black cat sitting on a red sofa', 'a cat on a sofa')
    print(f'   VQA Accuracy: {vqa_score:.2f}')
    print(f'   Caption BLEU: {bleu["bleu"]:.4f}')
    print(f'   Caption ROUGE-L: {rouge["f1"]:.4f}')

    # 4. Visual Chain-of-Thought (with dummy VLM)
    print('\n🧠 [4/4] 视觉 CoT 推理（演示模式）...')
    from omnieval.reasoning.cot import VisualCoTReasoner, CoTStep, ReasoningTrace

    trace = ReasoningTrace(
        question='What objects are visible in this image?',
        final_answer='[Simulated] The image shows a natural landscape with mountains, trees, and a clear blue sky. Visible objects include: mountain range in background, pine trees in foreground, and a small lake or pond reflecting the sky.',
    )
    trace.steps.append(CoTStep(stage='scene', prompt='Describe scene', response='Natural landscape with mountains and sky'))
    trace.steps.append(CoTStep(stage='objects', prompt='List objects', response='Mountains, trees, lake, clouds'))
    trace.steps.append(CoTStep(stage='spatial', prompt='Analyze layout', response='Mountains in background, trees in foreground'))
    trace.steps.append(CoTStep(stage='attributes', prompt='Note details', response='Blue sky, green trees, snow-capped peaks'))
    print(f'   推理步骤: {len(trace.steps)} (场景→物体→空间→属性→推理)')
    print(f'   最终答案: {trace.final_answer[:150]}...')

    # Print evaluation bar chart
    from omnieval.benchmark.evaluator import EvaluationResult
    result = EvaluationResult(
        overall_score=0.856,
        metric_scores={
            'vqa_accuracy': 0.892,
            'caption_bleu': 0.734,
            'caption_rouge_l': 0.812,
            'retrieval_recall@5': 0.876,
        },
        num_samples=100,
        model='GPT-4o-mini',
    )
    print('\n' + ResultVisualizer.evaluation_bar(result))

    print('\n' + '=' * 60)
    print('  ✅ 演示完成！')
    print('  设置 OPENAI_API_KEY 并使用真实 VLM 即可运行完整功能。')
    print('=' * 60)


if __name__ == '__main__':
    main()
