"""Evaluation metrics for multimodal tasks.

Provides metrics for VQA, image captioning, and multimodal retrieval.
"""

from __future__ import annotations

import logging
import re
from collections import Counter

logger = logging.getLogger(__name__)


def compute_vqa_accuracy(
    predicted: str,
    ground_truth: str | list[str],
    exact_match: bool = True,
) -> float:
    """Compute VQA accuracy: how well the predicted answer matches ground truth.

    Supports both exact match and keyword-based scoring.

    Args:
        predicted: Model's predicted answer.
        ground_truth: Expected answer or list of acceptable answers.
        exact_match: If True, requires exact match. If False, uses word overlap.

    Returns:
        Score between 0 and 1.
    """
    predicted = predicted.strip().lower()
    predicted = re.sub(r'[^\w\s]', '', predicted)

    if isinstance(ground_truth, str):
        ground_truth = [ground_truth]

    ground_truth = [gt.strip().lower() for gt in ground_truth]
    ground_truth = [re.sub(r'[^\w\s]', '', gt) for gt in ground_truth]

    if exact_match:
        return 1.0 if any(predicted == gt for gt in ground_truth) else 0.0

    if not predicted:
        return 0.0

    # Word overlap scoring
    pred_words = set(predicted.split())
    max_overlap = 0.0
    for gt in ground_truth:
        gt_words = set(gt.split())
        if not gt_words:
            continue
        intersection = pred_words & gt_words
        overlap = len(intersection) / max(len(gt_words), len(pred_words))
        max_overlap = max(max_overlap, overlap)

    return max_overlap


def compute_caption_bleu(
    hypothesis: str,
    reference: str,
    max_n: int = 4,
) -> dict[str, float]:
    """Compute BLEU score for image captioning.

    Implements a simplified BLEU (Bilingual Evaluation Understudy)
    that measures n-gram precision between hypothesis and reference.

    Args:
        hypothesis: Generated caption.
        reference: Ground-truth caption.
        max_n: Maximum n-gram order (default: 4).

    Returns:
        Dict with 'precision' for each n and 'bleu' score.
    """
    hyp_tokens = _tokenize(hypothesis)
    ref_tokens = _tokenize(reference)

    if not hyp_tokens:
        return {'bleu': 0.0}

    precisions: dict[int, float] = {}
    for n in range(1, max_n + 1):
        hyp_ngrams = _get_ngrams(hyp_tokens, n)
        ref_ngrams = _get_ngrams(ref_tokens, n)

        if not hyp_ngrams:
            precisions[n] = 0.0
            continue

        # Count matches
        ref_counter = Counter(ref_ngrams)
        match_count = 0
        for ng in hyp_ngrams:
            if ref_counter.get(ng, 0) > 0:
                match_count += 1
                ref_counter[ng] -= 1

        precisions[n] = match_count / len(hyp_ngrams)

    # Brevity penalty
    bp = min(1.0, len(ref_tokens) / max(len(hyp_tokens), 1))

    # Geometric mean of precisions
    if all(p == 0 for p in precisions.values()):
        bleu = 0.0
    else:
        log_sum = sum(
            (1 / max_n) * (p if p > 0 else 1e-10)
            for p in precisions.values()
        )
        bleu = bp * (log_sum ** (1 / max_n))

    return {
        'bleu': bleu,
        **{f'p{n}': precisions[n] for n in precisions},
        'brevity_penalty': bp,
    }


def compute_caption_rouge(
    hypothesis: str,
    reference: str,
) -> dict[str, float]:
    """Compute ROUGE-L score for caption evaluation.

    Measures the longest common subsequence (LCS) between
    hypothesis and reference.

    Args:
        hypothesis: Generated caption.
        reference: Ground-truth caption.

    Returns:
        Dict with precision, recall, and f1 scores.
    """
    hyp_tokens = _tokenize(hypothesis)
    ref_tokens = _tokenize(reference)

    lcs_len = _lcs_length(hyp_tokens, ref_tokens)
    if not hyp_tokens or not ref_tokens:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    precision = lcs_len / len(hyp_tokens)
    recall = lcs_len / len(ref_tokens)
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {'precision': precision, 'recall': recall, 'f1': f1}


def compute_retrieval_recall_at_k(
    relevant_items: set[str],
    retrieved_items: list[str],
    k: int | None = None,
) -> float:
    """Compute Recall@K for retrieval tasks.

    Args:
        relevant_items: Set of relevant item identifiers.
        retrieved_items: Ordered list of retrieved item identifiers.
        k: Cutoff (if None, uses len(retrieved_items)).

    Returns:
        Recall@K score.
    """
    if not relevant_items:
        return 0.0

    k = k or len(retrieved_items)
    retrieved_at_k = retrieved_items[:k]
    relevant_retrieved = sum(1 for item in retrieved_at_k if item in relevant_items)
    return relevant_retrieved / len(relevant_items)


def _tokenize(text: str) -> list[str]:
    """Tokenize text into words (supports Chinese + English)."""
    text = text.lower().strip()

    tokens: list[str] = []
    # Chinese characters as individual tokens
    for char in re.findall(r'[\u4e00-\u9fff]', text):
        tokens.append(char)
    # English words
    for word in re.findall(r'[a-z0-9]+', text):
        tokens.append(word)

    return tokens


def _get_ngrams(tokens: list[str], n: int) -> list[str]:
    """Generate n-grams from a list of tokens."""
    if len(tokens) < n:
        return [' '.join(tokens)]
    return [' '.join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Compute longest common subsequence length."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[n][m]
