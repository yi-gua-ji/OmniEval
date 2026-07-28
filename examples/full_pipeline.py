"""Full OmniEval pipeline with real VLM and retrieval.

This example demonstrates:
1. Loading and analyzing images
2. Building a multimodal retrieval index
3. Running VLM evaluation on a benchmark
4. Visual chain-of-thought reasoning
5. Generating evaluation reports

Requires OPENAI_API_KEY for real VLM features.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

logging.basicConfig(level=logging.WARNING)

from omnieval.benchmark.evaluator import BenchmarkSuite, MultimodalEvaluator
from omnieval.benchmark.metrics import compute_vqa_accuracy, compute_caption_bleu
from omnieval.core.image import ImageProcessor
from omnieval.core.schemas import EvaluationSample
from omnieval.retrieval.encoder import MultimodalEncoder
from omnieval.retrieval.retriever import ImageTextRetriever
from omnieval.viz.render import ResultVisualizer


def main() -> None:
    """Run the full OmniEval pipeline demo."""
    api_key = os.environ.get('OPENAI_API_KEY', '')

    print('=' * 70)
    print('  OmniEval 完整管线演示')
    print('=' * 70)

    # 1. Image Processing
    print('\n📷 [1/5] 图片处理...')
    proc = ImageProcessor()
    print(f'   图片处理引擎就绪')
    print(f'   支持格式: {", ".join(sorted(proc.SUPPORTED_FORMATS))}')

    # 2. Multimodal Encoder
    print('\n🔤 [2/5] 多模态编码器...')
    encoder = MultimodalEncoder()
    print(f'   嵌入维度: {encoder.dimension}')

    # Demonstrate text encoding
    texts = [
        'A person walking on a beach at sunset',
        'A busy city street with cars and buildings',
        'A cat sleeping on a windowsill',
        'Mountains covered in snow under a blue sky',
    ]
    text_embeddings = encoder.encode_texts(texts)
    print(f'   已编码 {len(text_embeddings)} 段文本')

    # Show similarity matrix
    print('\n   📊 文本相似度矩阵:')
    for i, t1 in enumerate(texts[:3]):
        for j, t2 in enumerate(texts[:3]):
            if i < j:
                sim = encoder.compute_similarity(text_embeddings[i], text_embeddings[j])
                print(f'     [{i}] vs [{j}]: {sim:.4f}')

    # 3. Retrieval Index (if images exist)
    print('\n🔍 [3/5] 多模态检索...')
    retriever = ImageTextRetriever(encoder)
    print(f'   检索器就绪 (top_k=10)')
    print(f'   使用: retriever.index_image("path/to/image.jpg") 添加图片')
    print(f'   使用: retriever.search("text query") 进行图文检索')

    # 4. VLM Integration
    print('\n🤖 [4/5] VLM 集成...')
    if api_key:
        from omnieval.vlm.clients import OpenAIVisionClient
        vlm = OpenAIVisionClient(model='gpt-4o-mini', api_key=api_key)
        print(f'   VLM: {vlm._model}')

        # Visual CoT Reasoning
        from omnieval.reasoning.cot import VisualCoTReasoner
        reasoner = VisualCoTReasoner(vlm)
        print(f'   CoT 推理器就绪')
    else:
        from omnieval.vlm.clients import DummyVLMClient
        vlm = DummyVLMClient()
        print('   OPENAI_API_KEY 未设置，使用 DummyVLM')
        vlm = None

    # 5. Evaluation
    print('\n📊 [5/5] 评测系统...')
    evaluator = MultimodalEvaluator(vlm)

    # Create a sample benchmark
    benchmark = BenchmarkSuite(
        name='Demo Benchmark',
        samples=[
            EvaluationSample(
                question='What is shown in this image?',
                image_path='example.jpg',
                ground_truth='A cat sitting on a chair',
                task='vqa',
            ),
        ],
        task_type='mixed',
    )
    print(f'   评测器就绪 (基准: {benchmark.name}, {len(benchmark.samples)} 样本)')

    # Run evaluation if VLM is available
    if api_key and vlm:
        result = evaluator.evaluate_benchmark(benchmark)
        print('\n' + ResultVisualizer.evaluation_bar(result))
    else:
        print('\n   配置 API Key 后可运行完整评测。')
        print('   展示示例评估结果:')
        from omnieval.benchmark.evaluator import EvaluationResult
        demo_result = EvaluationResult(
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
        print('\n' + ResultVisualizer.evaluation_bar(demo_result))

    print('\n' + '=' * 70)
    print('  ✅ 演示完成！')
    print('=' * 70)


if __name__ == '__main__':
    main()
