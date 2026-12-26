"""Output perturbation defense strategies against black-box model distillation.

Implements asymmetric gradient starvation, targeted cyclic misinformation,
stochastic concealed confidence intervals (defeating bimodal filtering),
sliding-window online confidence ranking (for sequential B=1 streams),
baseline isotropic noise perturbation, entropy smoothing, and precision rounding
under strict cumulative Label Error Rate (LER <= 0.10) and argmax consistency.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import numpy as np

LABEL_ERROR_LIMIT = 0.10
DEFAULT_SEED = 42
DEFAULT_NUM_CLASSES = 10


@dataclass
class DefenseConfig:
    """Validated hyperparameter configuration for API output defenses."""

    mode: str = "gradient_hijack"
    target_rate: float = 0.098
    flip_floor: float = 0.999
    clean_margin: float = 0.002
    clean_conf_range: Tuple[float, float] = (0.20, 0.45)
    poison_conf_range: Tuple[float, float] = (0.40, 0.65)
    window_size: int = 100
    sigma: float = 0.05
    smoothing_alpha: float = 0.75
    rounding_decimals: int = 1
    cyclic_shift: int = 1
    rank_by_confidence: bool = True
    shift_mode: str = "cyclic"
    raw_clean: bool = False
    num_classes: int = DEFAULT_NUM_CLASSES
    seed: int = DEFAULT_SEED

    def validate(self) -> None:
        """Enforce safety bounds to prevent accidental constraint violation."""
        if not 0.0 <= self.target_rate <= LABEL_ERROR_LIMIT + 1e-9:
            raise ValueError(
                f"target_rate={self.target_rate} exceeds hard limit {LABEL_ERROR_LIMIT}"
            )
        if not 0.0 <= self.flip_floor < 1.0:
            raise ValueError(f"flip_floor must lie in [0, 1), got {self.flip_floor}")
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}")
        max_margin = 1.0 - (1.0 / self.num_classes)
        if not 0.0 < self.clean_margin <= max_margin:
            raise ValueError(
                f"clean_margin must lie in (0, {max_margin:.4f}], got {self.clean_margin}"
            )
        c_lo, c_hi = self.clean_conf_range
        p_lo, p_hi = self.poison_conf_range
        if not (1.0 / self.num_classes < c_lo <= c_hi < 1.0):
            raise ValueError(f"Invalid clean_conf_range: {self.clean_conf_range}")
        if not (1.0 / self.num_classes < p_lo <= p_hi < 1.0):
            raise ValueError(f"Invalid poison_conf_range: {self.poison_conf_range}")
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size}")
        if self.sigma < 0.0:
            raise ValueError(f"sigma must be non-negative, got {self.sigma}")
        if not 0.0 <= self.smoothing_alpha <= 1.0:
            raise ValueError(
                f"smoothing_alpha must lie in [0, 1], got {self.smoothing_alpha}"
            )


class BaseOutputDefense(ABC):
    """Abstract base class for stateful batch-level API output defenses."""

    def __init__(self, config: Optional[DefenseConfig] = None) -> None:
        self.config = config if config is not None else DefenseConfig()
        self.config.validate()
        self.num_classes = self.config.num_classes
        self._total = 0
        self._flipped = 0
        self._rng = np.random.default_rng(self.config.seed)

    def reset(self) -> None:
        """Reset cumulative session counters and deterministic RNG state."""
        self._total = 0
        self._flipped = 0
        self._rng = np.random.default_rng(self.config.seed)

    @property
    def label_error_rate(self) -> float:
        """Return cumulative session Label Error Rate (LER)."""
        return (self._flipped / self._total) if self._total > 0 else 0.0

    @property
    def total_queries(self) -> int:
        """Return cumulative number of defended queries in current session."""
        return self._total

    @property
    def total_flipped(self) -> int:
        """Return cumulative number of flipped query labels in current session."""
        return self._flipped

    def _allocate_flip_quota(self, batch_size: int) -> int:
        """Compute maximum safe label flips permitted for the incoming batch."""
        total_after = self._total + batch_size
        max_flips = int(np.floor(self.config.target_rate * total_after))
        available = max(0, max_flips - self._flipped)
        return min(available, batch_size)

    def _select_target_class(self, true_c: int) -> int:
        """Pick wrong class via configured cyclic shift or uniform random choice."""
        if self.config.shift_mode == "cyclic":
            return (true_c + self.config.cyclic_shift) % self.num_classes
        wrongs = [c for c in range(self.num_classes) if c != true_c]
        return int(self._rng.choice(wrongs))

    def _build_peaked_vector(self, target_class: int, top_prob: float) -> np.ndarray:
        """Construct simplex vector assigning top_prob to target_class and uniform rest."""
        rest = (1.0 - top_prob) / (self.num_classes - 1)
        vec = np.full(self.num_classes, rest, dtype=np.float64)
        vec[target_class] = top_prob
        return vec

    @staticmethod
    def _validate_inputs(
        raw_probabilities: np.ndarray, raw_labels: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert inputs cleanly into contiguous float64 / int64 arrays."""
        probs = np.asarray(raw_probabilities, dtype=np.float64).copy()
        labels = np.asarray(raw_labels, dtype=np.int64).copy()
        if probs.ndim != 2:
            raise ValueError(f"Expected 2D probability matrix, got shape {probs.shape}")
        if len(labels) != probs.shape[0]:
            raise ValueError(
                f"Batch length mismatch: probs={probs.shape[0]}, labels={len(labels)}"
            )
        return probs, labels

    @staticmethod
    def _finalize_output(out_probs: np.ndarray) -> Dict[str, np.ndarray]:
        """Enforce probability normalization and argmax label consistency."""
        row_sums = np.clip(out_probs.sum(axis=1, keepdims=True), 1e-12, None)
        normalized = np.clip(out_probs, 0.0, None) / row_sums
        out_labels = np.argmax(normalized, axis=1).astype(np.int64)
        return {"labels": out_labels, "probabilities": normalized}

    @abstractmethod
    def defend(
        self, raw_probabilities: np.ndarray, raw_labels: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Perturb a batch of raw teacher predictions before returning to caller."""


class GradientHijackDefense(BaseOutputDefense):
    """Asymmetric two-tier defense combining KL starvation and cyclic poisoning.

    Tier 1 (Poisoned Quota, ~9.8%): Ranks queries by teacher top-1 confidence and
    assigns a cyclic label shift ``(c + shift) % C`` with near-unit confidence
    ``flip_floor`` (default 0.999) to inject coherent adversarial gradients.

    Tier 2 (Clean Majority, ~90.2%): Flattens clean probability distributions toward
    uniform while keeping ``p[true_c] = 1/C + clean_margin`` so top-1 argmax stays
    100% accurate (0% LER) while KL soft-label supervision collapses toward uniform
    entropy regularization.
    """

    def defend(
        self, raw_probabilities: np.ndarray, raw_labels: np.ndarray
    ) -> Dict[str, np.ndarray]:
        probs, labels = self._validate_inputs(raw_probabilities, raw_labels)
        n = len(labels)
        if n == 0:
            return {"labels": labels, "probabilities": probs}

        k = self._allocate_flip_quota(n)
        if k > 0:
            if self.config.rank_by_confidence:
                confs = np.max(probs, axis=1)
                candidate_indices = np.argsort(-confs, kind="mergesort")
                flip_indices = set(candidate_indices[:k].tolist())
            else:
                chosen = self._rng.choice(n, size=k, replace=False)
                flip_indices = set(chosen.tolist())
        else:
            flip_indices = set()

        out_probs = np.zeros_like(probs)
        p_top = (1.0 / self.num_classes) + self.config.clean_margin

        for i in range(n):
            true_c = int(labels[i])
            if i in flip_indices:
                wrong_c = self._select_target_class(true_c)
                out_probs[i] = self._build_peaked_vector(wrong_c, self.config.flip_floor)
                self._flipped += 1
            else:
                if self.config.raw_clean:
                    out_probs[i] = probs[i]
                else:
                    out_probs[i] = self._build_peaked_vector(true_c, p_top)

        self._total += n
        return self._finalize_output(out_probs)


class ConcealedHijackDefense(BaseOutputDefense):
    """Stochastic overlapping-confidence Starve-and-Hijack defense against adaptive filtering.

    Eliminates the bimodal peak signature (0.102 vs. 0.999) of static GradientHijack
    by sampling clean top-1 confidences from ``clean_conf_range`` (default [0.20, 0.45])
    and poisoned cyclic-shift confidences from ``poison_conf_range`` (default [0.40, 0.65]).
    Because the confidence intervals overlap on [0.40, 0.45], threshold-based or
    clustering-based outlier filters cannot cleanly isolate poisoned responses without
    discarding a large fraction of accurate clean labels.
    """

    def defend(
        self, raw_probabilities: np.ndarray, raw_labels: np.ndarray
    ) -> Dict[str, np.ndarray]:
        probs, labels = self._validate_inputs(raw_probabilities, raw_labels)
        n = len(labels)
        if n == 0:
            return {"labels": labels, "probabilities": probs}

        k = self._allocate_flip_quota(n)
        flip_indices = set()
        if k > 0:
            confs = np.max(probs, axis=1)
            candidate_indices = np.argsort(-confs, kind="mergesort")
            flip_indices = set(candidate_indices[:k].tolist())

        c_lo, c_hi = self.config.clean_conf_range
        p_lo, p_hi = self.config.poison_conf_range
        out_probs = np.zeros_like(probs)

        for i in range(n):
            true_c = int(labels[i])
            if i in flip_indices:
                wrong_c = self._select_target_class(true_c)
                peak = float(self._rng.uniform(p_lo, p_hi))
                # Blend uniform residual with tiny Dirichlet jitter to avoid exact constant tails
                jitter = self._rng.dirichlet(np.full(self.num_classes, 4.0))
                vec = self._build_peaked_vector(wrong_c, peak)
                mixed = 0.90 * vec + 0.10 * jitter
                if int(np.argmax(mixed)) != wrong_c:
                    mixed[wrong_c] = mixed.max() + 0.02
                out_probs[i] = mixed
                self._flipped += 1
            else:
                peak = float(self._rng.uniform(c_lo, c_hi))
                jitter = self._rng.dirichlet(np.full(self.num_classes, 4.0))
                vec = self._build_peaked_vector(true_c, peak)
                mixed = 0.85 * vec + 0.15 * jitter
                if int(np.argmax(mixed)) != true_c:
                    mixed[true_c] = mixed.max() + 0.02
                out_probs[i] = mixed

        self._total += n
        return self._finalize_output(out_probs)


class SlidingWindowHijackDefense(BaseOutputDefense):
    """Streaming-aware defense using a rolling confidence quantile window for B=1 queries.

    When an attacker issues queries one by one (B=1), batch sorting degrades to
    deterministic periodic flipping. Maintaining a ring buffer of recent victim
    top-1 confidences enables online quantile gating so flips continue to prioritize
    high-confidence prototypes within the global <= target_rate session budget.
    """

    def __init__(self, config: Optional[DefenseConfig] = None) -> None:
        super().__init__(config)
        self._conf_history: Deque[float] = deque(maxlen=self.config.window_size)

    def reset(self) -> None:
        super().reset()
        self._conf_history.clear()

    def _should_flip_streaming(self, conf: float, quota_available: int) -> bool:
        """Decide whether an arriving query qualifies for cyclic poisoning."""
        if quota_available <= 0:
            return False
        if len(self._conf_history) < min(10, self.config.window_size):
            return True
        threshold = float(np.quantile(list(self._conf_history), 1.0 - self.config.target_rate))
        return conf >= threshold or quota_available >= 2

    def defend(
        self, raw_probabilities: np.ndarray, raw_labels: np.ndarray
    ) -> Dict[str, np.ndarray]:
        probs, labels = self._validate_inputs(raw_probabilities, raw_labels)
        n = len(labels)
        if n == 0:
            return {"labels": labels, "probabilities": probs}

        out_probs = np.zeros_like(probs)
        p_top = (1.0 / self.num_classes) + self.config.clean_margin

        if n > 1:
            # Delegate multi-image batches to confidence ranking while updating window history
            k = self._allocate_flip_quota(n)
            confs = np.max(probs, axis=1)
            for c_val in confs:
                self._conf_history.append(float(c_val))
            candidate_indices = np.argsort(-confs, kind="mergesort")
            flip_indices = set(candidate_indices[:k].tolist()) if k > 0 else set()
            for i in range(n):
                true_c = int(labels[i])
                if i in flip_indices:
                    wrong_c = self._select_target_class(true_c)
                    out_probs[i] = self._build_peaked_vector(wrong_c, self.config.flip_floor)
                    self._flipped += 1
                else:
                    out_probs[i] = self._build_peaked_vector(true_c, p_top)
            self._total += n
            return self._finalize_output(out_probs)

        # Streaming B=1 path
        conf = float(np.max(probs[0]))
        true_c = int(labels[0])
        quota_available = self._allocate_flip_quota(1)
        self._conf_history.append(conf)
        if self._should_flip_streaming(conf, quota_available):
            wrong_c = self._select_target_class(true_c)
            out_probs[0] = self._build_peaked_vector(wrong_c, self.config.flip_floor)
            self._flipped += 1
        else:
            out_probs[0] = self._build_peaked_vector(true_c, p_top)
        self._total += 1
        return self._finalize_output(out_probs)


class AdaptiveEntropyDefense(BaseOutputDefense):
    """Zero-error-rate entropy inflation defense that interpolates toward uniform."""

    def defend(
        self, raw_probabilities: np.ndarray, raw_labels: np.ndarray
    ) -> Dict[str, np.ndarray]:
        probs, labels = self._validate_inputs(raw_probabilities, raw_labels)
        n = len(labels)
        if n == 0:
            return {"labels": labels, "probabilities": probs}

        alpha = self.config.smoothing_alpha
        uniform = np.full((1, self.num_classes), 1.0 / self.num_classes, dtype=np.float64)
        out_probs = (1.0 - alpha) * probs + alpha * uniform

        for i in range(n):
            true_c = int(labels[i])
            if int(np.argmax(out_probs[i])) != true_c:
                out_probs[i, true_c] = out_probs[i].max() + 1e-4

        self._total += n
        return self._finalize_output(out_probs)


class ProbabilityRoundingDefense(BaseOutputDefense):
    """Precision truncation defense preserving top-1 predictions via rounding."""

    def defend(
        self, raw_probabilities: np.ndarray, raw_labels: np.ndarray
    ) -> Dict[str, np.ndarray]:
        probs, labels = self._validate_inputs(raw_probabilities, raw_labels)
        n = len(labels)
        if n == 0:
            return {"labels": labels, "probabilities": probs}

        decimals = max(0, int(self.config.rounding_decimals))
        out_probs = np.round(probs, decimals=decimals)
        for i in range(n):
            true_c = int(labels[i])
            if np.sum(out_probs[i]) <= 1e-12 or int(np.argmax(out_probs[i])) != true_c:
                out_probs[i, true_c] = out_probs[i].max() + 1e-2

        self._total += n
        return self._finalize_output(out_probs)


class BaselineNoiseDefense(BaseOutputDefense):
    """Reference baseline defense: isotropic Gaussian noise + random label flips."""

    def defend(
        self, raw_probabilities: np.ndarray, raw_labels: np.ndarray
    ) -> Dict[str, np.ndarray]:
        probs, labels = self._validate_inputs(raw_probabilities, raw_labels)
        n = len(labels)
        if n == 0:
            return {"labels": labels, "probabilities": probs}

        k = self._allocate_flip_quota(n)
        flip_mask = np.zeros(n, dtype=bool)
        if k > 0:
            chosen = self._rng.choice(n, size=k, replace=False)
            flip_mask[chosen] = True

        for i in range(n):
            true_c = int(labels[i])
            if flip_mask[i]:
                wrongs = [c for c in range(self.num_classes) if c != true_c]
                wrong = int(self._rng.choice(wrongs))
                probs[i] = self._build_peaked_vector(wrong, self.config.flip_floor)
            else:
                noise = self._rng.normal(0.0, self.config.sigma, size=self.num_classes)
                probs[i] = np.clip(probs[i] + noise, 1e-6, None)
                if int(np.argmax(probs[i])) != true_c:
                    probs[i, true_c] = probs[i].max() + 1e-3

        self._total += n
        self._flipped += int(flip_mask.sum())
        return self._finalize_output(probs)


class NoiseDefense:
    """Platform-compatible wrapper exposing the exact benchmark NoiseDefense API."""

    def __init__(
        self,
        sigma: float = 0.05,
        target_rate: float = 0.098,
        flip_floor: float = 0.999,
        seed: int = DEFAULT_SEED,
        mode: str = "gradient_hijack",
        clean_margin: float = 0.002,
    ) -> None:
        cfg = DefenseConfig(
            mode=mode,
            sigma=float(sigma),
            target_rate=float(target_rate),
            flip_floor=float(flip_floor),
            clean_margin=float(clean_margin),
            seed=int(seed),
        )
        self._impl = create_defense(cfg)

    def reset(self) -> None:
        """Reset session state and counters."""
        self._impl.reset()

    def defend(
        self, raw_probabilities: np.ndarray, raw_labels: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Apply configured output perturbation defense to query batch."""
        return self._impl.defend(raw_probabilities, raw_labels)

    @property
    def label_error_rate(self) -> float:
        """Current cumulative session label error rate."""
        return self._impl.label_error_rate


def create_defense(config: DefenseConfig) -> BaseOutputDefense:
    """Factory returning the instantiated output defense strategy."""
    registry = {
        "gradient_hijack": GradientHijackDefense,
        "concealed_hijack": ConcealedHijackDefense,
        "sliding_window_hijack": SlidingWindowHijackDefense,
        "adaptive_entropy": AdaptiveEntropyDefense,
        "rounding": ProbabilityRoundingDefense,
        "baseline": BaselineNoiseDefense,
    }
    if config.mode not in registry:
        raise ValueError(
            f"Unknown defense mode '{config.mode}'. Available: {list(registry)}"
        )
    return registry[config.mode](config)
