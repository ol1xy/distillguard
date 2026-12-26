"""Comprehensive unit and contract test suite for DistillGuard."""

import os
import unittest

import numpy as np

from distillguard import (
    APISecurityGateway,
    AdaptiveEntropyDefense,
    BaselineNoiseDefense,
    ConcealedHijackDefense,
    DefenseConfig,
    GradientHijackDefense,
    NoiseDefense,
    ProbabilityRoundingDefense,
    SlidingWindowHijackDefense,
    check_package_metadata,
    run_static_security_scan,
    verify_runtime_contracts,
)
from distillguard.diagnostics import evaluate_threshold_filter_evasion, mean_sd_ci95


class TestDistillGuardStrategies(unittest.TestCase):
    """Validate configuration safety bounds, defense modes, and session invariants."""

    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        self.probs = rng.dirichlet(np.ones(10), size=500)
        self.probs[0] = np.array([0.01] * 9 + [0.91])
        self.probs[0] /= self.probs[0].sum()
        self.labels = np.argmax(self.probs, axis=1).astype(np.int64)

    def test_config_rejects_excessive_error_rate(self) -> None:
        cfg = DefenseConfig(target_rate=0.15)
        with self.assertRaises(ValueError):
            cfg.validate()

    def test_gradient_hijack_exact_quota_and_flattening(self) -> None:
        defense = GradientHijackDefense(DefenseConfig(target_rate=0.098))
        out1 = defense.defend(self.probs[:256], self.labels[:256])
        out2 = defense.defend(self.probs[256:], self.labels[256:])

        all_lbls = np.concatenate([out1["labels"], out2["labels"]])
        all_probs = np.vstack([out1["probabilities"], out2["probabilities"]])

        flipped = int(np.sum(all_lbls != self.labels))
        self.assertEqual(flipped, 49)
        self.assertAlmostEqual(defense.label_error_rate, 0.098, places=6)
        self.assertTrue(np.array_equal(all_lbls, np.argmax(all_probs, axis=1)))
        self.assertTrue(np.allclose(all_probs.sum(axis=1), 1.0))

    def test_concealed_hijack_eliminates_extreme_peak(self) -> None:
        defense = ConcealedHijackDefense(DefenseConfig(mode="concealed_hijack", target_rate=0.098))
        out = defense.defend(self.probs, self.labels)
        is_pois = out["labels"] != self.labels
        evasion = evaluate_threshold_filter_evasion(out["probabilities"], is_pois, thresholds=(0.50,))
        self.assertLessEqual(defense.label_error_rate, 0.10)
        self.assertTrue(np.array_equal(out["labels"], np.argmax(out["probabilities"], axis=1)))
        # Ensure tau=0.50 no longer cleanly separates 100% of poisoned items without collateral or missed flips
        self.assertLess(float(np.max(out["probabilities"])), 0.80)
        self.assertIn("tau_0.50", evasion)

    def test_sliding_window_streaming_b1_quota(self) -> None:
        defense = SlidingWindowHijackDefense(
            DefenseConfig(mode="sliding_window_hijack", target_rate=0.098, window_size=50)
        )
        preds = []
        for i in range(500):
            out = defense.defend(self.probs[i : i + 1], self.labels[i : i + 1])
            preds.append(int(out["labels"][0]))
        ler = float(np.mean(np.array(preds) != self.labels))
        self.assertLessEqual(ler, 0.10)
        self.assertGreater(ler, 0.05)

    def test_adaptive_entropy_zero_label_errors(self) -> None:
        defense = AdaptiveEntropyDefense(
            DefenseConfig(mode="adaptive_entropy", smoothing_alpha=0.8)
        )
        out = defense.defend(self.probs, self.labels)
        self.assertTrue(np.array_equal(out["labels"], self.labels))
        self.assertEqual(defense.label_error_rate, 0.0)

    def test_rounding_defense_preserves_argmax(self) -> None:
        defense = ProbabilityRoundingDefense(
            DefenseConfig(mode="rounding", rounding_decimals=1)
        )
        out = defense.defend(self.probs, self.labels)
        self.assertTrue(np.array_equal(out["labels"], self.labels))
        self.assertTrue(np.allclose(out["probabilities"].sum(axis=1), 1.0))

    def test_baseline_noise_stays_within_budget(self) -> None:
        defense = BaselineNoiseDefense(DefenseConfig(mode="baseline", target_rate=0.09))
        out = defense.defend(self.probs, self.labels)
        ler = float(np.mean(out["labels"] != self.labels))
        self.assertLessEqual(ler, 0.10)

    def test_noise_defense_platform_parity(self) -> None:
        nd = NoiseDefense(mode="gradient_hijack", target_rate=0.098, flip_floor=0.999)
        res = nd.defend(self.probs, self.labels)
        self.assertAlmostEqual(nd.label_error_rate, 0.098, places=6)
        self.assertEqual(len(res["labels"]), 500)


class TestSecurityGatewayAndAudit(unittest.TestCase):
    """Validate API gateway budget checks, telemetry, packaging, and AST security scan."""

    def test_gateway_budget_enforcement(self) -> None:
        def dummy_model(x: np.ndarray) -> np.ndarray:
            p = np.full((len(x), 10), 0.05)
            p[:, 0] = 0.55
            return p

        gw = APISecurityGateway(
            dummy_model, defense=GradientHijackDefense(), budget=10
        )
        res = gw.query(np.zeros((10, 1, 28, 28)))
        self.assertEqual(len(res["labels"]), 10)
        with self.assertRaises(RuntimeError):
            gw.query(np.zeros((1, 1, 28, 28)))

        audit = gw.audit()
        self.assertTrue(audit.argmax_consistent)
        self.assertTrue(audit.normalized_valid)
        self.assertTrue(audit.within_error_limit)

    def test_static_scan_packaging_and_contracts_clean(self) -> None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pkg_dir = os.path.join(repo_root, "distillguard")
        scan = run_static_security_scan(pkg_dir)
        self.assertTrue(scan["clean"], msg=f"Findings: {scan['findings']}")
        self.assertGreaterEqual(scan["core_non_benchmark_lines"], 1000)
        meta = check_package_metadata(repo_root)
        self.assertTrue(meta["all_present"], msg=f"Metadata: {meta}")
        contracts = verify_runtime_contracts()
        self.assertTrue(contracts["all_passed"], msg=f"Contracts: {contracts}")

    def test_ci95_helper(self) -> None:
        stats = mean_sd_ci95([0.25, 0.27, 0.26, 0.28, 0.24])
        self.assertAlmostEqual(stats["mean"], 0.26, places=6)
        self.assertGreater(stats["ci95"], 0.0)


if __name__ == "__main__":
    unittest.main()
