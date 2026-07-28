"""OmniEval Interactive Web UI.

Multimodal understanding dashboard with image analysis,
VLM evaluation, retrieval visualization, and CoT reasoning.

Usage:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import streamlit as st

logging.getLogger('omnieval').setLevel(logging.WARNING)

st.set_page_config(
    page_title='OmniEval 多模态评测',
    page_icon='🧬',
    layout='wide',
)

st.title('🧬 OmniEval — 多模态视觉理解评测平台')
st.markdown(
    '**全模态视觉语言理解与评测引擎** — 图片分析 · 图文检索 · VLM 评测 · 视觉推理'
)

with st.sidebar:
    st.header('⚙️ 配置')
    api_key = st.text_input('OpenAI API Key（可选）', type='password',
                             help='留空使用演示模式')
    st.markdown('---')
    st.markdown('### 🧩 模块状态')
    st.success('✅ Core - 数据结构')
    st.success('✅ Image - 图片处理')
    st.success('✅ VLM - 多模型接口')
    st.success('✅ Retrieval - 图文检索')
    st.success('✅ Benchmark - 评测指标')
    st.success('✅ CoT - 视觉推理')
    st.success('✅ Viz - 可视化')
    st.markdown('---')
    st.markdown('### ℹ️ 关于')
    st.markdown(
        '**OmniEval** v0.1.0\n\n'
        '多模态视觉语言理解与评测框架。\n\n'
        '支持 CLIP 图文检索、VLM 评测、\n'
        '视觉 CoT 推理和可视化分析。'
    )

tab1, tab2, tab3, tab4 = st.tabs(['🖼️ 图片分析', '🔍 图文检索', '📊 评测', '🧠 推理'])

with tab1:
    st.header('🖼️ 图片分析')
    uploaded = st.file_uploader('上传图片', type=['jpg', 'jpeg', 'png', 'webp', 'bmp'])

    if uploaded:
        from PIL import Image
        import numpy as np
        from omnieval.core.image import ImageProcessor
        from io import BytesIO

        image = Image.open(BytesIO(uploaded.read())).convert('RGB')
        proc = ImageProcessor()

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption=uploaded.name, use_container_width=True)
        with col2:
            st.markdown('**图片属性**')
            st.json({
                '文件名': uploaded.name,
                '尺寸': f'{image.width}x{image.height}',
                '宽高比': f'{image.width / image.height:.2f}',
                '格式': image.format or 'Unknown',
            })

            features = proc.extract_features(image)
            st.markdown('**图像特征**')
            st.json({
                '亮度均值': f'{features["brightness"]:.1f}',
                '边缘强度': f'{features["edge_intensity"]:.1f}',
                '颜色均值 (RGB)': [f'{c:.0f}' for c in features['color_mean']],
            })

        with st.expander('🔬 网格分割预览', expanded=False):
            tiles = proc.split_grid(image, 2, 2)
            cols = st.columns(4)
            for i, tile in enumerate(tiles):
                cols[i].image(tile, caption=f'区块 {i+1}', use_container_width=True)

with tab2:
    st.header('🔍 图文检索')
    st.markdown('**跨模态检索：用文字搜索图片**')

    query = st.text_input('输入检索词', placeholder='例如: a cat sitting on a couch', key='retrieval_query')

    if query:
        from omnieval.retrieval.encoder import MultimodalEncoder
        encoder = MultimodalEncoder()
        embedding = encoder.encode_text(query)
        st.info(f'✅ 查询已编码 (维度: {len(embedding)})')

        # Demo: show similarity with sample texts
        st.markdown('**📊 与示例文本的相似度**')
        demo_texts = [
            'A cat on a sofa',
            'A dog in a park',
            'Mountains and snow',
            'A busy city street',
        ]
        demo_embs = encoder.encode_texts(demo_texts)

        for text, emb in zip(demo_texts, demo_embs):
            sim = encoder.compute_similarity(embedding, emb)
            bar = '█' * int(sim * 20)
            st.markdown(f'`{bar:<20}` **{sim:.4f}** — {text}')

        st.warning('将图片放入 `images/` 目录并使用 `retriever.index_directory()` 索引后，可进行真实图文检索。')

with tab3:
    st.header('📊 评测')
    st.markdown('**多模态模型评估指标计算器**')

    col1, col2 = st.columns(2)
    with col1:
        predicted = st.text_area('预测文本', value='a black cat sitting on a red sofa', height=100)
    with col2:
        reference = st.text_area('参考文本', value='a cat on a sofa', height=100)

    if st.button('计算指标', type='primary'):
        from omnieval.benchmark.metrics import (
            compute_vqa_accuracy,
            compute_caption_bleu,
            compute_caption_rouge,
        )

        vqa = compute_vqa_accuracy(predicted, reference, exact_match=False)
        bleu = compute_caption_bleu(predicted, reference)
        rouge = compute_caption_rouge(predicted, reference)

        st.markdown('### 评测结果')
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('VQA Accuracy', f'{vqa:.2%}')
        m2.metric('BLEU', f'{bleu["bleu"]:.4f}')
        m3.metric('ROUGE-L Precision', f'{rouge["precision"]:.4f}')
        m4.metric('ROUGE-L Recall', f'{rouge["recall"]:.4f}')

        st.markdown('**BLEU N-gram 精度**')
        for n in range(1, 5):
            key = f'p{n}'
            if key in bleu:
                st.markdown(f'- P{n}: {bleu[key]:.4f}')

with tab4:
    st.header('🧠 视觉链式推理 (CoT)')
    st.markdown('**分步视觉推理：场景 → 物体 → 空间 → 属性 → 推理**')

    reasoning_stages = [
        ('🌍 场景理解', '描述整体场景、环境和背景'),
        ('🔍 物体检测', '识别图中所有可见物体和人'),
        ('📐 空间关系', '分析布局、前后景和位置关系'),
        ('🎨 属性识别', '识别颜色、纹理、文字等细节'),
        ('💡 最终推理', '综合所有信息得出最终结论'),
    ]

    for emoji, desc in reasoning_stages:
        with st.expander(f'{emoji} {desc}', expanded=False):
            st.code(f'// {desc}\n// 需要 VLM API Key 来运行真实推理\n// 输出: 该阶段的分析结果', language='text')

    if api_key:
        st.success('✅ API Key 已配置，上传图片后可使用真实 VLM 运行 CoT 推理。')
    else:
        st.info('配置 OpenAI API Key 可运行真实的视觉链式推理。')

st.markdown('---')
st.markdown(
    '<div style="text-align: center; color: #888;">'
    'OmniEval v0.1.0 | CLIP 多模态检索 · VLM 评测 · 视觉 CoT 推理'
    '</div>',
    unsafe_allow_html=True,
)
