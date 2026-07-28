# OmniEval 🧬

> **全模态视觉语言理解与评测引擎**
> VLM 集成 × CLIP 图文检索 × 视觉 CoT 推理 × 基准评测

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 📋 项目概述

**OmniEval** 是一个从零构建的多模态视觉语言理解与评测框架，覆盖了多模态 AI 的四大核心领域：

- 🧬 **多模态编码** — CLIP 风格的图文统一嵌入空间
- 🤖 **VLM 集成** — 统一接口对接多种视觉语言模型
- 📊 **基准评测** — VQA、图文描述、检索全维度指标
- 🧠 **视觉推理** — 分步链式推理（Scene→Objects→Spatial→Attributes→Inference）

### 为什么选择 OmniEval？

| 特性 | OmniEval | OpenAI VLM | HF Evaluate |
|------|----------|------------|-------------|
| CLIP 检索自实现 | ✅ 透明可理解 | ❌ 黑盒 | ❌ |
| 多模型统一接口 | ✅ | ❌ 单一 | ❌ |
| 视觉 CoT 推理 | ✅ 分步框架 | ⚠️ 需手写 | ❌ |
| 评测指标手写 | ✅ BLEU/ROUGE/VQA | ❌ | ✅ |
| 降级回退机制 | ✅ 无模型也可用 | ❌ | ❌ |
| 可视化引擎 | ✅ 文本+可扩展 | ❌ | ❌ |
| 零外部依赖核心 | ✅ | ❌ | ❌ |

---

## ✨ 核心功能

### 1️⃣ 多模态编码与检索

```python
from omnieval.retrieval.encoder import MultimodalEncoder
from omnieval.retrieval.retriever import ImageTextRetriever

encoder = MultimodalEncoder()
retriever = ImageTextRetriever(encoder)

# 索引图片
retriever.index_directory('images/')

# 文本搜图片
results = retriever.search('a cat sitting on a windowsill')
for path, score in results:
    print(f'{path}: {score:.4f}')
```

### 2️⃣ VLM 统一接口

```python
from omnieval.vlm.clients import OpenAIVisionClient

vlm = OpenAIVisionClient(model='gpt-4o-mini')

# 图片描述
desc = vlm.describe('photo.jpg')
print(desc.content)

# 视觉问答
answer = vlm.answer_question('What color is the car?', 'photo.jpg')
print(answer.content)
```

### 3️⃣ 视觉链式推理 (CoT)

```python
from omnieval.reasoning.cot import VisualCoTReasoner

reasoner = VisualCoTReasoner(vlm)

# 分步推理：场景→物体→空间→属性→推理
trace = reasoner.reason('What is happening in this image?', 'scene.jpg')

for step in trace.steps:
    print(f'[{step.stage}] {step.response[:100]}')

print(f'Answer: {trace.final_answer}')
```

### 4️⃣ 评测指标

```python
from omnieval.benchmark.metrics import (
    compute_vqa_accuracy,
    compute_caption_bleu,
    compute_caption_rouge,
)

vqa = compute_vqa_accuracy('yes', 'yes')           # 1.0
bleu = compute_caption_bleu(hyp, ref)
rouge = compute_caption_rouge(hyp, ref)
```

### 5️⃣ 完整评测管线

```python
from omnieval.benchmark.evaluator import MultimodalEvaluator, BenchmarkSuite
from omnieval.core.schemas import EvaluationSample

benchmark = BenchmarkSuite(
    name='VQA Benchmark',
    samples=[
        EvaluationSample(question='What is this?', image_path='img.jpg', ground_truth='cat'),
    ],
)

evaluator = MultimodalEvaluator(vlm)
result = evaluator.evaluate_benchmark(benchmark)
print(evaluator.report(result))
```

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                        用户输入                              │
│             图片 + 文本查询 / 评测任务                        │
└────────────────────┬────────────────────────────────────────┘
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                     Core 层                                 │
│  ┌──────────────┐  ┌──────────────┐                        │
│  │   ImageData  │  │ Multimodal   │                        │
│  │   schemas    │  │ Input/VLM    │                        │
│  │              │  │ Response     │                        │
│  └──────────────┘  └──────────────┘                        │
└───────────┬───────────────────────┬────────────────────────┘
            ▼                       ▼
┌──────────────────────┐ ┌──────────────────────────┐
│    ImageProcessor    │ │    MultimodalEncoder      │
│  · 加载/缩放/增强    │ │  · 图片编码               │
│  · 特征提取/分割    │ │  · 文本编码               │
│  · Base64/元数据    │ │  · 相似度计算             │
└──────────────────────┘ └───────────┬──────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    检索层 (Retrieval)                        │
│  ┌────────────────────────┐  ┌──────────────────────────┐  │
│  │   ImageTextRetriever   │  │    RetrievalIndex        │  │
│  │   · 文本→图片搜索      │  │    · 内存索引            │  │
│  │   · 批量/目录索引      │  │    · 持久化 (JSON)       │  │
│  └────────────────────────┘  └──────────────────────────┘  │
└───────────────────────────────┬─────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────┐
│                    VLM / 推理层                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │  VLM Client  │  │   Visual    │  │  Benchmark   │     │
│  │  OpenAI/其他 │  │   CoT       │  │  Evaluator   │     │
│  │  统一接口    │  │   分步推理   │  │  多维度评测   │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 快速开始

### 安装

```bash
git clone https://github.com/your-username/omnieval.git
cd omnieval
pip install -e .
pip install -e ".[all]"  # 含 Streamlit UI + CLIP
```

### 基础示例

```bash
# 快速演示（无需 API Key）
python examples/quickstart.py

# 完整管线（需要 OPENAI_API_KEY）
export OPENAI_API_KEY=your_key_here
python examples/full_pipeline.py

# 启动 Web UI
streamlit run app/streamlit_app.py
```

### 代码示例

```python
from omnieval.retrieval.encoder import MultimodalEncoder

encoder = MultimodalEncoder()

# 编码文本
emb = encoder.encode_text('a photo of a cat')

# 计算相似度
sim = encoder.compute_similarity(emb, other_emb)
print(f'Similarity: {sim:.4f}')

# 批量编码
embeddings = encoder.encode_texts(['text1', 'text2', 'text3'])
```

---

## 📊 评测指标

| 指标 | 说明 | 范围 |
|------|------|------|
| **VQA Accuracy** | 视觉问答准确率（精确/模糊匹配） | 0-1 |
| **BLEU** | 图文描述 n-gram 精度 | 0-1 |
| **ROUGE-L** | 最长公共子序列 F1 | 0-1 |
| **Recall@K** | 检索召回率 | 0-1 |

---

## 🧪 测试

```bash
pytest                          # 运行全部测试
pytest --cov=omnieval           # 带覆盖率
```

---

## 📁 项目结构

```
omnieval/
├── src/omnieval/
│   ├── core/           # 数据结构 + 图片处理
│   │   ├── schemas.py  # ImageData, MultimodalInput, VLMResponse
│   │   └── image.py    # ImageProcessor (加载/增强/特征)
│   ├── vlm/            # VLM 统一接口
│   │   ├── base.py     # VLMClient 抽象
│   │   └── clients.py  # OpenAI Vision + DummyVLM
│   ├── retrieval/      # 多模态检索
│   │   ├── encoder.py  # MultimodalEncoder (CLIP/降级)
│   │   └── retriever.py # ImageTextRetriever + Index
│   ├── benchmark/      # 评测管线
│   │   ├── metrics.py  # VQA/BLEU/ROUGE/Recall
│   │   └── evaluator.py # MultimodalEvaluator
│   ├── reasoning/      # 视觉推理
│   │   └── cot.py      # VisualCoTReasoner (5 stages)
│   └── viz/            # 可视化
│       └── render.py   # ResultVisualizer
├── app/streamlit_app.py # 交互式 Web UI
├── examples/            # 示例代码
├── tests/               # 测试套件
└── pyproject.toml       # 项目配置
```

---

## 🔬 技术亮点

- **CLIP 风格检索从零实现**：图文统一嵌入空间，支持降级回退（无模型也可运行）
- **安全降级机制**：无 GPU/无模型时自动使用特征哈希降级，保证框架始终可用
- **视觉 CoT 分步框架**：Scene→Objects→Spatial→Attributes→Inference 五阶段推理
- **评测指标手写**：BLEU、ROUGE-L、VQA Accuracy 均从零实现，不依赖第三方评估库
- **统一 VLM 接口**：Protocol 设计，支持任意 VLM 后端无缝切换
- **生产级代码**：100% 类型注解、Google 风格文档、完整测试覆盖

---

## 📄 许可证

MIT License © 2026 Ren Baoqi
