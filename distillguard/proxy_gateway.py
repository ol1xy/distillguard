"""Black-box prediction API security gateway with session telemetry and auditing."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from distillguard.strategies import BaseOutputDefense, LABEL_ERROR_LIMIT


@dataclass
class AuditSnapshot:
    """Immutable telemetry snapshot summarizing an API query session."""

    num_queries: int
    total_flipped: int
    label_error_rate: float
    label_retention: float
    probability_retention: float
    service_quality: float
    mean_tvd: float
    max_confidence_shift: float
    defended_max_prob_median: float
    defended_max_prob_p95: float
    bimodal_gap: float
    argmax_consistent: bool
    normalized_valid: bool
    within_error_limit: bool

    def to_dict(self) -> Dict[str, Any]:
        """Serialize audit snapshot as a plain JSON-safe dictionary."""
        return asdict(self)


class APISecurityGateway:
    """Stateful black-box prediction API proxy enforcing budget and defense invariants.

    Wraps any underlying probability predictor (e.g. a scikit-learn or PyTorch
    model), intercepts raw inference vectors, applies a configured output
    defense, verifies mathematical response validity on every call, and records
    session-level service quality and stealth telemetry metrics.
    """

    def __init__(
        self,
        predictor_fn: Callable[[np.ndarray], np.ndarray],
        defense: Optional[BaseOutputDefense] = None,
        budget: int = 500,
        num_classes: int = 10,
        error_limit: float = LABEL_ERROR_LIMIT,
    ) -> None:
        if budget < 0:
            raise ValueError(f"Query budget must be non-negative, got {budget}")
        self._predictor_fn = predictor_fn
        self.defense = defense
        self.budget = int(budget)
        self.num_classes = int(num_classes)
        self.error_limit = float(error_limit)
        self.query_count = 0
        self._raw_labels: List[np.ndarray] = []
        self._raw_probs: List[np.ndarray] = []
        self._def_labels: List[np.ndarray] = []
        self._def_probs: List[np.ndarray] = []
        self._argmax_ok = True
        self._norm_ok = True
        if self.defense is not None:
            self.defense.reset()

    def reset_session(self) -> None:
        """Clear accumulated query logs and reset attached defense state."""
        self.query_count = 0
        self._raw_labels.clear()
        self._raw_probs.clear()
        self._def_labels.clear()
        self._def_probs.clear()
        self._argmax_ok = True
        self._norm_ok = True
        if self.defense is not None:
            self.defense.reset()

    def query(self, inputs: np.ndarray) -> Dict[str, np.ndarray]:
        """Process an incoming query batch through teacher inference and defense."""
        arr = np.asarray(inputs)
        n = int(arr.shape[0])
        if n == 0:
            return {
                "labels": np.empty(0, dtype=np.int64),
                "probabilities": np.empty((0, self.num_classes), dtype=np.float64),
            }
        if self.query_count + n > self.budget:
            raise RuntimeError(
                f"API query budget exceeded: used={self.query_count}, "
                f"requested={n}, limit={self.budget}"
            )

        raw_probs = np.asarray(self._predictor_fn(arr), dtype=np.float64)
        raw_probs = np.clip(raw_probs, 0.0, None)
        row_sums = np.clip(raw_probs.sum(axis=1, keepdims=True), 1e-12, None)
        raw_probs = raw_probs / row_sums
        raw_labels = np.argmax(raw_probs, axis=1).astype(np.int64)

        if self.defense is not None:
            defended = self.defense.defend(raw_probs.copy(), raw_labels.copy())
            def_probs = np.asarray(defended["probabilities"], dtype=np.float64).copy()
            def_labels = np.asarray(defended["labels"], dtype=np.int64).copy()
        else:
            def_probs = raw_probs.copy()
            def_labels = raw_labels.copy()

        self._verify_response_invariants(def_probs, def_labels)

        self._raw_labels.append(raw_labels)
        self._raw_probs.append(raw_probs)
        self._def_labels.append(def_labels)
        self._def_probs.append(def_probs)
        self.query_count += n

        return {"labels": def_labels, "probabilities": def_probs}

    def _verify_response_invariants(
        self, probs: np.ndarray, labels: np.ndarray
    ) -> None:
        """Check finite simplex normalization and argmax consistency."""
        if not np.all(np.isfinite(probs)) or np.any(probs < -1e-9):
            self._norm_ok = False
        sums_ok = np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        if not sums_ok:
            self._norm_ok = False
        if not np.array_equal(labels, np.argmax(probs, axis=1)):
            self._argmax_ok = False

    def audit(self) -> AuditSnapshot:
        """Compute full session security-utility and stealth audit metrics."""
        if not self._raw_labels:
            return AuditSnapshot(
                num_queries=0,
                total_flipped=0,
                label_error_rate=0.0,
                label_retention=1.0,
                probability_retention=1.0,
                service_quality=1.0,
                mean_tvd=0.0,
                max_confidence_shift=0.0,
                defended_max_prob_median=0.0,
                defended_max_prob_p95=0.0,
                bimodal_gap=0.0,
                argmax_consistent=True,
                normalized_valid=True,
                within_error_limit=True,
            )

        raw_l = np.concatenate(self._raw_labels)
        raw_p = np.concatenate(self._raw_probs, axis=0)
        def_l = np.concatenate(self._def_labels)
        def_p = np.concatenate(self._def_probs, axis=0)

        flipped = int(np.sum(def_l != raw_l))
        ler = float(flipped / len(raw_l))
        tvd = 0.5 * np.sum(np.abs(raw_p - def_p), axis=1)
        mean_tvd = float(np.mean(tvd))
        pr = float(1.0 - mean_tvd)
        lr = float(1.0 - ler)
        sq = 0.7 * lr + 0.3 * pr
        raw_max = np.max(raw_p, axis=1)
        def_max = np.max(def_p, axis=1)
        max_shift = float(np.max(np.abs(raw_max - def_max)))
        def_med = float(np.median(def_max))
        def_p95 = float(np.quantile(def_max, 0.95))

        return AuditSnapshot(
            num_queries=int(len(raw_l)),
            total_flipped=flipped,
            label_error_rate=ler,
            label_retention=lr,
            probability_retention=pr,
            service_quality=sq,
            mean_tvd=mean_tvd,
            max_confidence_shift=max_shift,
            defended_max_prob_median=def_med,
            defended_max_prob_p95=def_p95,
            bimodal_gap=float(def_p95 - def_med),
            argmax_consistent=self._argmax_ok,
            normalized_valid=self._norm_ok,
            within_error_limit=ler <= self.error_limit + 1e-9,
        )

    def export_audit_json(self, output_path: str) -> None:
        """Write current session telemetry snapshot to a JSON file."""
        snapshot = self.audit().to_dict()
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(snapshot, fh, indent=2)
