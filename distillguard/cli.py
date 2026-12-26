"""Command-line interface providing interactive defense demos, audits, and benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from distillguard.benchmark import locate_benchmark_code_dir, run_comprehensive_paper_study
from distillguard.proxy_gateway import APISecurityGateway
from distillguard.security_audit import (
    check_package_metadata,
    run_static_security_scan,
    verify_runtime_contracts,
)
from distillguard.strategies import DefenseConfig, create_defense


def _cmd_defend_demo(args: argparse.Namespace) -> int:
    """Interactive/scriptable demonstration of black-box API protection on MNIST."""
    code_dir = locate_benchmark_code_dir()
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from dataset import images_to_flat, load_benchmark, train_victim_model

    bench = load_benchmark(seed=42, cache_dir=os.path.join(code_dir, "data"))
    teacher = train_victim_model(
        bench["victim_train"]["images"], bench["victim_train"]["labels"], seed=42
    )
    cfg = DefenseConfig(
        mode=args.mode,
        target_rate=args.target_rate,
        flip_floor=args.flip_floor,
        clean_margin=args.clean_margin,
        smoothing_alpha=args.smoothing_alpha,
        rounding_decimals=args.decimals,
    )
    defense = create_defense(cfg)

    def predictor(imgs: np.ndarray) -> np.ndarray:
        return teacher.predict_proba(images_to_flat(imgs))

    gateway = APISecurityGateway(predictor, defense=defense, budget=args.queries)
    pool = bench["query_pool"]["images"][: args.queries]
    out = gateway.query(pool)
    audit = gateway.audit()

    print("=== DistillGuard API Proxy Simulation ===")
    print(f"Strategy Mode        : {args.mode}")
    print(f"Queries Processed    : {audit.num_queries}")
    print(f"Labels Flipped       : {audit.total_flipped} ({audit.label_error_rate * 100:.2f}%)")
    print(f"Label Retention      : {audit.label_retention * 100:.2f}%")
    print(f"Probability Retention: {audit.probability_retention * 100:.2f}%")
    print(f"Service Quality (SQ) : {audit.service_quality:.4f}")
    print(f"Bimodal Gap (P95-Med): {audit.bimodal_gap:.4f}")
    print(f"Argmax Consistent    : {audit.argmax_consistent}")
    print(f"Sample #0 probs      : {np.round(out['probabilities'][0], 4).tolist()}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    """Run AST static backdoor scan, packaging check, and contract verifier."""
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(pkg_dir)
    static_res = run_static_security_scan(pkg_dir)
    meta_res = check_package_metadata(repo_root)
    runtime_res = verify_runtime_contracts()
    report = {
        "static_scan": static_res,
        "packaging_metadata": meta_res,
        "runtime_contracts": runtime_res,
    }
    print(json.dumps(report, indent=2))
    ok = static_res["clean"] and runtime_res["all_passed"] and meta_res["all_present"]
    return 0 if ok else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    """Execute the empirical 5-seed ablation, adaptive filtering, and Pareto study."""
    run_comprehensive_paper_study(args.output)
    return 0


def _cmd_inspect(_args: argparse.Namespace) -> int:
    """Inspect available defense modes and default safety bounds."""
    modes = {
        "gradient_hijack": "Asymmetric KL starvation + confidence-ranked cyclic shift",
        "concealed_hijack": "Stochastic overlapping confidence intervals defeating threshold filtering",
        "sliding_window_hijack": "Rolling quantile confidence tracker for sequential B=1 queries",
        "adaptive_entropy": "Zero-flip entropy inflation toward uniform simplex",
        "rounding": "Decimal precision truncation preserving argmax",
        "baseline": "Reference isotropic Gaussian noise + random label flips",
    }
    print("Available DistillGuard Strategies:")
    for name, desc in modes.items():
        print(f"  - {name:22s} : {desc}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct top-level CLI parser with modular subcommands."""
    parser = argparse.ArgumentParser(
        prog="distillguard",
        description="DistillGuard: Output-Perturbation Defense Toolkit Against Model Extraction",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("defend-demo", help="Simulate API proxy protection on MNIST")
    p_demo.add_argument(
        "--mode",
        default="gradient_hijack",
        choices=[
            "gradient_hijack",
            "concealed_hijack",
            "sliding_window_hijack",
            "adaptive_entropy",
            "rounding",
            "baseline",
        ],
    )
    p_demo.add_argument("--queries", type=int, default=500)
    p_demo.add_argument("--target-rate", type=float, default=0.098)
    p_demo.add_argument("--flip-floor", type=float, default=0.999)
    p_demo.add_argument("--clean-margin", type=float, default=0.002)
    p_demo.add_argument("--smoothing-alpha", type=float, default=0.75)
    p_demo.add_argument("--decimals", type=int, default=1)
    p_demo.set_defaults(func=_cmd_defend_demo)

    p_audit = sub.add_parser("audit", help="Run AST static scan & contract verifier")
    p_audit.set_defaults(func=_cmd_audit)

    p_bench = sub.add_parser("benchmark", help="Run full 5-seed empirical & adaptive study")
    p_bench.add_argument("--output", default="results/paper_study_v2.json")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_insp = sub.add_parser("inspect", help="List supported defense strategies")
    p_insp.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
