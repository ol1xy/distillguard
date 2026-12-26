"""Statistical diagnostics, bimodal stealth analysis, and suppression metrics."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

_LN2 = math.log(2.0)
_RANDOM_LEVEL = 0.10
_EPS = 1e-12

# Two-sided 95% Student-t critical values indexed by sample count n (2..10)
_T_CRIT_95 = {
    2: 12.706,
    3: 4.303,
    4: 3.182,
    5: 2.776,
    6: 2.571,
    7: 2.447,
    8: 2.365,
    9: 2.306,
    10: 2.262,
}


def mean_sd_ci95(values: Sequence[float]) -> Dict[str, float]:
    """Compute sample mean, sample SD, and 95% t-interval half-width."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "sd": 0.0, "ci95": 0.0, "n": 0}
    mean_v = float(np.mean(arr))
    if n == 1:
        return {"mean": mean_v, "sd": 0.0, "ci95": 0.0, "n": 1}
    sd_v = float(np.std(arr, ddof=1))
    t_val = _T_CRIT_95.get(n, 1.96)
    ci95 = float(t_val * (sd_v / math.sqrt(n)))
    return {"mean": mean_v, "sd": sd_v, "ci95": ci95, "n": int(n)}


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Compute per-sample JSD(p, q) in nats, strictly bounded in [0, ln(2)]."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    p_arr = p_arr / np.clip(p_arr.sum(axis=1, keepdims=True), _EPS, None)
    q_arr = q_arr / np.clip(q_arr.sum(axis=1, keepdims=True), _EPS, None)
    mid = 0.5 * (p_arr + q_arr)
    kl_p = np.sum(
        np.where(p_arr > _EPS, p_arr * np.log(np.clip(p_arr / mid, _EPS, None)), 0.0),
        axis=1,
    )
    kl_q = np.sum(
        np.where(q_arr > _EPS, q_arr * np.log(np.clip(q_arr / mid, _EPS, None)), 0.0),
        axis=1,
    )
    return np.clip(0.5 * (kl_p + kl_q), 0.0, _LN2)


def compute_suppression_metrics(
    la0: float,
    pa0: float,
    la_d: float,
    pa_d: float,
    ler: float,
    sq: float,
) -> Dict[str, float]:
    """Compute normalized benchmark suppression, attack, and defense scores."""
    hard_sup = max(0.0, min(1.0, (la0 - la_d) / max(la0 - _RANDOM_LEVEL, _EPS)))
    soft_sup = max(0.0, min(1.0, (pa0 - pa_d) / max(pa0, _EPS)))
    distill_sup = 0.8 * hard_sup + 0.2 * soft_sup
    d_score = 0.0 if ler > 0.10 + 1e-9 else (0.75 * distill_sup + 0.25 * sq)
    a_score = 0.8 * la_d + 0.2 * pa_d
    return {
        "label_agreement": float(la_d),
        "probability_agreement": float(pa_d),
        "attack_score": float(a_score),
        "hard_suppression": float(hard_sup),
        "soft_suppression": float(soft_sup),
        "distillation_suppression": float(distill_sup),
        "defense_score": float(d_score),
    }


def evaluate_threshold_filter_evasion(
    defended_probs: np.ndarray,
    is_poisoned: np.ndarray,
    thresholds: Iterable[float] = (0.35, 0.45, 0.50, 0.60),
) -> Dict[str, Dict[str, float]]:
    """Measure poisoned-detection precision, recall, and clean loss under max-prob filters."""
    max_p = np.max(defended_probs, axis=1)
    poison_mask = np.asarray(is_poisoned, dtype=bool)
    clean_mask = ~poison_mask
    report: Dict[str, Dict[str, float]] = {}

    for tau in thresholds:
        flagged = max_p > float(tau)
        tp = int(np.sum(flagged & poison_mask))
        fp = int(np.sum(flagged & clean_mask))
        fn = int(np.sum((~flagged) & poison_mask))
        precision = float(tp / max(1, tp + fp))
        recall = float(tp / max(1, tp + fn))
        clean_discard_rate = float(fp / max(1, int(np.sum(clean_mask))))
        report[f"tau_{tau:.2f}"] = {
            "precision": precision,
            "recall": recall,
            "clean_discard_rate": clean_discard_rate,
            "retained_count": int(np.sum(~flagged)),
        }
    return report


def summarize_confidence_distribution(probs: np.ndarray) -> Tuple[float, float, float]:
    """Return (min_max_prob, median_max_prob, max_max_prob) across a probability batch."""
    max_p = np.max(np.asarray(probs, dtype=np.float64), axis=1)
    return float(np.min(max_p)), float(np.median(max_p)), float(np.max(max_p))
