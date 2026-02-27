"""Evaluation metrics for QA tasks."""

import re
from collections import Counter
from typing import List, Optional, Union


def normalize_answer(s: str) -> str:
    """
    Normalize answer string for comparison.

    Lower text and remove punctuation, articles, and extra whitespace.
    Standard normalization used in SQuAD, HotpotQA, etc.
    """
    s = s.lower()
    # Remove articles
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # Remove punctuation
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    # Normalize whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def exact_match(pred: str, gold: Union[str, List[str]]) -> float:
    """
    Compute exact match score.

    Args:
        pred: Predicted answer string
        gold: Gold answer(s) - can be single string or list of acceptable answers

    Returns:
        1.0 if normalized pred matches any gold answer, else 0.0
    """
    if isinstance(gold, str):
        gold = [gold]

    pred_norm = normalize_answer(pred)
    return 1.0 if any(pred_norm == normalize_answer(g) for g in gold) else 0.0


def f1_score(pred: str, gold: Union[str, List[str]]) -> float:
    """
    Compute token-level F1 score.

    Args:
        pred: Predicted answer string
        gold: Gold answer(s) - returns max F1 across all gold answers

    Returns:
        F1 score in [0, 1]
    """
    if isinstance(gold, str):
        gold = [gold]

    pred_tokens = normalize_answer(pred).split()

    best_f1 = 0.0
    for g in gold:
        gold_tokens = normalize_answer(g).split()

        if len(pred_tokens) == 0 and len(gold_tokens) == 0:
            best_f1 = max(best_f1, 1.0)
            continue
        if len(pred_tokens) == 0 or len(gold_tokens) == 0:
            continue

        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())

        if num_same == 0:
            continue

        precision = num_same / len(pred_tokens)
        recall = num_same / len(gold_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)

    return best_f1


def soft_match_score(pred: str, gold: str) -> float:
    """
    Fuzzy string matching score using rapidfuzz.

    Useful for messy/noisy answers. Falls back to 0.0 if rapidfuzz unavailable.
    """
    try:
        from rapidfuzz.fuzz import ratio as fuzz_ratio
        return fuzz_ratio(normalize_answer(pred), normalize_answer(gold)) / 100.0
    except ImportError:
        return 0.0


class MetricsTracker:
    """Track and aggregate metrics over multiple samples."""

    def __init__(self):
        self.ems: List[float] = []
        self.f1s: List[float] = []
        self.tokens: List[int] = []
        self.rewards: List[float] = []

    def update(self, pred: str, gold: str, tokens_used: int, reward: Optional[float] = None):
        """Record metrics for one sample."""
        self.ems.append(exact_match(pred, gold))
        self.f1s.append(f1_score(pred, gold))
        self.tokens.append(tokens_used)
        if reward is not None:
            self.rewards.append(reward)

    def summary(self) -> dict:
        """Return aggregated metrics."""
        import numpy as np
        return {
            "n": len(self.ems),
            "EM": float(np.mean(self.ems)) if self.ems else 0.0,
            "F1": float(np.mean(self.f1s)) if self.f1s else 0.0,
            "avg_tokens": float(np.mean(self.tokens)) if self.tokens else 0.0,
            "avg_reward": float(np.mean(self.rewards)) if self.rewards else 0.0,
        }
