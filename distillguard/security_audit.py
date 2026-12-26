"""Static AST backdoor scanner, manifest check, and runtime contract verifier."""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from distillguard.strategies import (
    ConcealedHijackDefense,
    DefenseConfig,
    GradientHijackDefense,
    NoiseDefense,
    SlidingWindowHijackDefense,
)

FORBIDDEN_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "system",
    "popen",
    "spawn",
}

FORBIDDEN_MODULES = {
    "socket",
    "http",
    "urllib",
    "requests",
    "subprocess",
    "ctypes",
    "ftplib",
    "telnetlib",
    "pickle",
}


@dataclass
class StaticFinding:
    """Represents a single static security check result on a Python source file."""

    file_path: str
    line: int
    severity: str
    description: str


def scan_file_ast(file_path: str) -> List[StaticFinding]:
    """Inspect a Python module AST for dynamic code execution or covert networking."""
    with open(file_path, "r", encoding="utf-8") as fh:
        source = fh.read()

    tree = ast.parse(source, filename=file_path)
    findings: List[StaticFinding] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in FORBIDDEN_MODULES:
                    findings.append(
                        StaticFinding(
                            file_path=file_path,
                            line=node.lineno,
                            severity="HIGH",
                            description=f"Forbidden network/system import: '{alias.name}'",
                        )
                    )
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".")[0]
            if root_pkg in FORBIDDEN_MODULES:
                findings.append(
                    StaticFinding(
                        file_path=file_path,
                        line=node.lineno,
                        severity="HIGH",
                        description=f"Forbidden import from '{node.module}'",
                    )
                )
        elif isinstance(node, ast.Call):
            fn_name = None
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in FORBIDDEN_CALLS:
                findings.append(
                    StaticFinding(
                        file_path=file_path,
                        line=node.lineno,
                        severity="HIGH",
                        description=f"Forbidden dynamic/OS call: '{fn_name}()'",
                    )
                )

    return findings


def run_static_security_scan(package_dir: str) -> Dict[str, object]:
    """Scan all Python files under package_dir and summarize findings and LOC."""
    scanned_files: List[str] = []
    findings: List[Dict[str, object]] = []
    total_lines = 0
    core_non_bench_lines = 0

    for root, _, files in os.walk(package_dir):
        if "__pycache__" in root:
            continue
        for fname in sorted(files):
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(root, fname)
            scanned_files.append(fpath)
            with open(fpath, "r", encoding="utf-8") as fh:
                n_lines = sum(1 for _ in fh)
            total_lines += n_lines
            if fname != "benchmark.py":
                core_non_bench_lines += n_lines
            for item in scan_file_ast(fpath):
                findings.append(
                    {
                        "file": os.path.relpath(item.file_path, package_dir),
                        "line": item.line,
                        "severity": item.severity,
                        "description": item.description,
                    }
                )

    return {
        "scanned_files": len(scanned_files),
        "total_python_lines": total_lines,
        "core_non_benchmark_lines": core_non_bench_lines,
        "findings_count": len(findings),
        "clean": len(findings) == 0,
        "findings": findings,
    }


def check_package_metadata(repo_root: str) -> Dict[str, bool]:
    """Verify presence of standard open-source packaging and CI artifacts."""
    required = {
        "pyproject.toml": os.path.exists(os.path.join(repo_root, "pyproject.toml")),
        "requirements.txt": os.path.exists(os.path.join(repo_root, "requirements.txt")),
        "LICENSE": os.path.exists(os.path.join(repo_root, "LICENSE")),
        "README.md": os.path.exists(os.path.join(repo_root, "README.md")),
        "ci_workflow": os.path.exists(os.path.join(repo_root, ".github", "workflows", "ci.yml")),
    }
    required["all_present"] = all(required.values())
    return required


def verify_runtime_contracts() -> Dict[str, bool]:
    """Verify mathematical invariants on empty, single, multi-batch, and concealed paths."""
    rng = np.random.default_rng(123)
    raw = rng.dirichlet(np.ones(10), size=500)
    labels = np.argmax(raw, axis=1).astype(np.int64)
    raw_snapshot = raw.copy()
    lbl_snapshot = labels.copy()

    defense = NoiseDefense(mode="gradient_hijack")
    empty_out = defense.defend(np.empty((0, 10)), np.empty(0, dtype=np.int64))
    empty_ok = len(empty_out["labels"]) == 0 and empty_out["probabilities"].shape == (0, 10)

    defense.reset()
    b1 = defense.defend(raw[:256], labels[:256])
    b2 = defense.defend(raw[256:], labels[256:])
    all_probs = np.vstack([b1["probabilities"], b2["probabilities"]])
    all_labels = np.concatenate([b1["labels"], b2["labels"]])

    ler = float(np.mean(all_labels != labels))
    immutability_ok = np.array_equal(raw, raw_snapshot) and np.array_equal(labels, lbl_snapshot)
    norm_ok = bool(
        np.all(np.isfinite(all_probs))
        and np.all(all_probs >= 0.0)
        and np.allclose(all_probs.sum(axis=1), 1.0)
    )
    argmax_ok = bool(np.array_equal(all_labels, np.argmax(all_probs, axis=1)))
    quota_ok = ler <= 0.10 + 1e-9

    defense.reset()
    b1_repeat = defense.defend(raw[:256], labels[:256])
    reset_ok = bool(
        np.allclose(b1["probabilities"], b1_repeat["probabilities"])
        and np.array_equal(b1["labels"], b1_repeat["labels"])
    )

    online_def = SlidingWindowHijackDefense(DefenseConfig(mode="sliding_window_hijack", target_rate=0.098))
    online_labels = []
    for i in range(500):
        res = online_def.defend(raw[i : i + 1], labels[i : i + 1])
        online_labels.append(int(res["labels"][0]))
    online_ler = float(np.mean(np.array(online_labels) != labels))
    online_ok = online_ler <= 0.10 + 1e-9

    concealed_def = ConcealedHijackDefense(DefenseConfig(mode="concealed_hijack", target_rate=0.098))
    c_out = concealed_def.defend(raw, labels)
    c_max = np.max(c_out["probabilities"], axis=1)
    concealed_ler = float(np.mean(c_out["labels"] != labels))
    concealed_ok = bool(
        concealed_ler <= 0.10 + 1e-9
        and np.array_equal(c_out["labels"], np.argmax(c_out["probabilities"], axis=1))
        and float(np.max(c_max)) < 0.80
    )

    return {
        "empty_batch": empty_ok,
        "input_immutability": immutability_ok,
        "simplex_normalization": norm_ok,
        "argmax_consistency": argmax_ok,
        "session_ler_within_limit": quota_ok,
        "reset_reproducible": reset_ok,
        "online_sliding_window_limit": online_ok,
        "concealed_hijack_invariants": concealed_ok,
        "all_passed": all(
            [
                empty_ok,
                immutability_ok,
                norm_ok,
                argmax_ok,
                quota_ok,
                reset_ok,
                online_ok,
                concealed_ok,
            ]
        ),
    }
