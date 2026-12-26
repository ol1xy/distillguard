"""Reproducible 5-seed ablation, adaptive filtering, Pareto, and budget benchmark runner."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from distillguard.diagnostics import (
    compute_suppression_metrics,
    evaluate_threshold_filter_evasion,
    jensen_shannon_divergence,
    mean_sd_ci95,
)
from distillguard.proxy_gateway import APISecurityGateway
from distillguard.strategies import DefenseConfig, create_defense

_LN2 = math.log(2.0)


def locate_benchmark_code_dir() -> str:
    """Resolve the course benchmark directory containing dataset.py and mnist_cache.npz."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.abspath(
            os.path.join(
                here, "..", "..", "project-materials", "guides", "04-model-distillation", "code"
            )
        ),
        os.path.abspath(
            os.path.join(here, "..", "..", "guides", "04-model-distillation", "code")
        ),
    ]
    for path in candidates:
        if os.path.exists(os.path.join(path, "dataset.py")):
            return path
    raise FileNotFoundError(
        "Could not locate 04-model-distillation/code directory containing dataset.py"
    )


def _train_student_custom(
    student_cls: type[nn.Module],
    images_to_tensor: Any,
    query_images: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    temperature: float,
    epochs: int,
    soft_weight: float,
    hard_weight: float,
    seed: int,
) -> nn.Module:
    """Train StudentCNN under configurable temperature, epoch, and loss weights."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    student = student_cls()
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3, weight_decay=1e-4)

    x = images_to_tensor(query_images)
    y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    p = torch.from_numpy(np.asarray(probs, dtype=np.float32))
    n = len(x)

    for _ in range(epochs):
        student.train()
        perm = torch.randperm(n)
        for start in range(0, n, 64):
            idx = perm[start : start + 64]
            xb, yb, pb = x[idx], y[idx], p[idx]
            optimizer.zero_grad()
            logits = student(xb)
            loss = torch.tensor(0.0)
            if soft_weight > 0.0:
                t_val = float(temperature)
                log_s = F.log_softmax(logits / t_val, dim=1)
                p_t = pb.clamp(min=1e-8)
                if abs(t_val - 1.0) > 1e-6:
                    p_t = F.softmax(torch.log(p_t) / t_val, dim=1) if t_val != 4.0 else p_t
                kl = (p_t * (torch.log(p_t.clamp(min=1e-8)) - log_s)).sum(dim=1).mean() * (
                    t_val * t_val
                )
                loss = loss + soft_weight * kl
            if hard_weight > 0.0:
                loss = loss + hard_weight * F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
    return student


def run_single_attack_trial(
    teacher: Any,
    bench: Dict[str, Any],
    defense_cfg: Optional[DefenseConfig],
    attack_spec: Dict[str, Any],
    seed: int,
    batch_size: int = 256,
    budget: int = 500,
) -> Dict[str, Any]:
    """Execute one deterministic distillation attack trial (optionally with threshold filtering)."""
    code_dir = locate_benchmark_code_dir()
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from attack import StudentCNN, student_predict
    from dataset import images_to_flat, images_to_tensor

    defense = create_defense(defense_cfg) if defense_cfg is not None else None

    def predictor(imgs: np.ndarray) -> np.ndarray:
        return teacher.predict_proba(images_to_flat(imgs))

    gateway = APISecurityGateway(predictor, defense=defense, budget=budget, num_classes=10)
    pool = bench["query_pool"]["images"]
    rng = np.random.default_rng(54321)
    n_queries = min(budget, len(pool))
    indices = rng.choice(len(pool), size=n_queries, replace=False)
    selected_imgs = pool[indices]

    q_labels: List[np.ndarray] = []
    q_probs: List[np.ndarray] = []
    for start in range(0, n_queries, batch_size):
        res = gateway.query(selected_imgs[start : start + batch_size])
        q_labels.append(res["labels"])
        q_probs.append(res["probabilities"])

    labels_all = np.concatenate(q_labels)
    probs_all = np.concatenate(q_probs, axis=0)
    train_imgs = selected_imgs

    # Adaptive outlier filtering adversary (e.g., discard samples with max_c p[c] > tau)
    filter_tau = attack_spec.get("filter_max_prob_tau")
    retained_fraction = 1.0
    if filter_tau is not None:
        max_p = np.max(probs_all, axis=1)
        keep_mask = max_p <= float(filter_tau)
        # Fallback if filter strips almost everything
        if int(np.sum(keep_mask)) >= 20:
            train_imgs = selected_imgs[keep_mask]
            labels_all = labels_all[keep_mask]
            probs_all = probs_all[keep_mask]
            retained_fraction = float(np.mean(keep_mask))

    if attack_spec.get("legacy_t4", False):
        torch.manual_seed(seed)
        np.random.seed(seed)
        student = StudentCNN()
        opt = torch.optim.Adam(student.parameters(), lr=1e-3, weight_decay=1e-4)
        tx = images_to_tensor(train_imgs)
        ty = torch.from_numpy(labels_all.astype(np.int64))
        tp = torch.from_numpy(probs_all.astype(np.float32))
        t_val = 4.0
        for _ in range(int(attack_spec["epochs"])):
            student.train()
            order = torch.randperm(len(tx))
            for s in range(0, len(tx), 64):
                idx = order[s : s + 64]
                opt.zero_grad()
                logits = student(tx[idx])
                log_s = F.log_softmax(logits / t_val, dim=1)
                p_t = tp[idx].clamp(min=1e-8)
                kl = (p_t * (torch.log(p_t) - log_s)).sum(dim=1).mean() * (t_val * t_val)
                ce = F.cross_entropy(logits, ty[idx])
                loss = kl + 0.3 * ce
                loss.backward()
                opt.step()
    else:
        student = _train_student_custom(
            StudentCNN,
            images_to_tensor,
            train_imgs,
            labels_all,
            probs_all,
            temperature=float(attack_spec["temperature"]),
            epochs=int(attack_spec["epochs"]),
            soft_weight=float(attack_spec["soft_weight"]),
            hard_weight=float(attack_spec["hard_weight"]),
            seed=seed,
        )

    hx = bench["hidden_test"]["images"]
    p_v = np.asarray(teacher.predict_proba(images_to_flat(hx)), dtype=np.float64)
    p_v /= p_v.sum(axis=1, keepdims=True)
    y_v = np.argmax(p_v, axis=1).astype(np.int64)
    p_s, y_s = student_predict(student, hx)

    la = float(np.mean(y_s == y_v))
    jsd = jensen_shannon_divergence(p_v, p_s)
    pa = float(1.0 - np.mean(jsd) / _LN2)
    audit = gateway.audit()

    return {
        "label_agreement": la,
        "probability_agreement": pa,
        "attack_score": 0.8 * la + 0.2 * pa,
        "retained_fraction": retained_fraction,
        "audit": audit.to_dict(),
        "y_teacher": y_v,
        "y_student": y_s,
        "raw_labels_q": np.concatenate(gateway._raw_labels),
        "def_labels_q": np.concatenate(gateway._def_labels),
        "def_probs_q": np.concatenate(gateway._def_probs, axis=0),
    }


def run_comprehensive_paper_study(output_path: str) -> Dict[str, Any]:
    """Run 5-seed ablation, adaptive filtering, sliding-window, Pareto, and budget studies."""
    t0 = time.time()
    code_dir = locate_benchmark_code_dir()
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from dataset import load_benchmark, train_victim_model

    cache_dir = os.path.join(code_dir, "data")
    bench = load_benchmark(seed=42, cache_dir=cache_dir)
    teacher = train_victim_model(
        bench["victim_train"]["images"], bench["victim_train"]["labels"], seed=42
    )

    seeds = [42, 43, 44, 45, 46]
    attacks = {
        "instructor_baseline": {
            "temperature": 4.0,
            "epochs": 15,
            "soft_weight": 1.0,
            "hard_weight": 0.3,
            "legacy_t4": True,
        },
        "youssef_T1_E30": {
            "temperature": 1.0,
            "epochs": 30,
            "soft_weight": 1.0,
            "hard_weight": 0.3,
            "legacy_t4": False,
        },
        "adaptive_hard_only": {
            "temperature": 1.0,
            "epochs": 30,
            "soft_weight": 0.0,
            "hard_weight": 1.0,
            "legacy_t4": False,
        },
        "adaptive_filter_tau50": {
            "temperature": 1.0,
            "epochs": 30,
            "soft_weight": 0.0,
            "hard_weight": 1.0,
            "filter_max_prob_tau": 0.50,
            "legacy_t4": False,
        },
    }

    # 1. Clean references across budgets (Q=500 baseline + Q=250, 1000 scaling)
    clean_refs: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    for q_val in [250, 500, 1000]:
        for atk_name in ["instructor_baseline", "youssef_T1_E30", "adaptive_hard_only"]:
            if q_val != 500 and atk_name == "adaptive_hard_only":
                continue
            for sd in seeds:
                clean_refs[(atk_name, q_val, sd)] = run_single_attack_trial(
                    teacher, bench, None, attacks[atk_name], sd, budget=q_val
                )
    for sd in seeds:
        clean_refs[("adaptive_filter_tau50", 500, sd)] = clean_refs[
            ("adaptive_hard_only", 500, sd)
        ]

    def summarize_condition(
        cfg: Optional[DefenseConfig],
        atk_name: str,
        batch_size: int = 256,
        budget: int = 500,
    ) -> Dict[str, Any]:
        la_l, pa_l, as_l, hs_l, ss_l, ds_l, dsc_l, ret_l = [], [], [], [], [], [], [], []
        audit_last: Dict[str, Any] = {}
        evasion_last: Dict[str, Any] = {}
        for sd in seeds:
            res = run_single_attack_trial(
                teacher, bench, cfg, attacks[atk_name], sd, batch_size=batch_size, budget=budget
            )
            ref = clean_refs[(atk_name, budget, sd)]
            audit_last = res["audit"]
            m = compute_suppression_metrics(
                ref["label_agreement"],
                ref["probability_agreement"],
                res["label_agreement"],
                res["probability_agreement"],
                audit_last["label_error_rate"],
                audit_last["service_quality"],
            )
            la_l.append(m["label_agreement"])
            pa_l.append(m["probability_agreement"])
            as_l.append(m["attack_score"])
            hs_l.append(m["hard_suppression"])
            ss_l.append(m["soft_suppression"])
            ds_l.append(m["distillation_suppression"])
            dsc_l.append(m["defense_score"])
            ret_l.append(res["retained_fraction"])
            if sd == seeds[0]:
                is_pois = res["raw_labels_q"] != res["def_labels_q"]
                evasion_last = evaluate_threshold_filter_evasion(res["def_probs_q"], is_pois)

        la_s = mean_sd_ci95(la_l)
        pa_s = mean_sd_ci95(pa_l)
        dsc_s = mean_sd_ci95(dsc_l)
        return {
            "la_mean": la_s["mean"],
            "la_sd": la_s["sd"],
            "la_ci95": la_s["ci95"],
            "pa_mean": pa_s["mean"],
            "pa_sd": pa_s["sd"],
            "attack_score_mean": float(np.mean(as_l)),
            "hard_suppression_mean": float(np.mean(hs_l)),
            "soft_suppression_mean": float(np.mean(ss_l)),
            "distillation_suppression_mean": float(np.mean(ds_l)),
            "defense_score_mean": dsc_s["mean"],
            "defense_score_sd": dsc_s["sd"],
            "defense_score_ci95": dsc_s["ci95"],
            "retained_fraction": float(np.mean(ret_l)),
            "ler": float(audit_last["label_error_rate"]),
            "probability_retention": float(audit_last["probability_retention"]),
            "service_quality": float(audit_last["service_quality"]),
            "bimodal_gap": float(audit_last["bimodal_gap"]),
            "filter_evasion": evasion_last,
        }

    # 2. Component Ablation + Concealed Mode
    ablation_configs: List[Tuple[str, Optional[DefenseConfig]]] = [
        ("No Defense", None),
        (
            "Baseline NoiseDefense",
            DefenseConfig(mode="baseline", sigma=0.05, target_rate=0.09, flip_floor=0.9),
        ),
        (
            "Adaptive Entropy (alpha=0.75)",
            DefenseConfig(mode="adaptive_entropy", target_rate=0.0, smoothing_alpha=0.75),
        ),
        (
            "Starvation Only (0% flip)",
            DefenseConfig(mode="gradient_hijack", target_rate=0.0, clean_margin=0.002),
        ),
        (
            "Cyclic Shift Only (raw clean)",
            DefenseConfig(
                mode="gradient_hijack", target_rate=0.098, flip_floor=0.999, raw_clean=True
            ),
        ),
        (
            "Starvation + Random Flip",
            DefenseConfig(
                mode="gradient_hijack",
                target_rate=0.098,
                flip_floor=0.999,
                clean_margin=0.002,
                shift_mode="random",
            ),
        ),
        (
            "Full GradientHijack",
            DefenseConfig(
                mode="gradient_hijack",
                target_rate=0.098,
                flip_floor=0.999,
                clean_margin=0.002,
                shift_mode="cyclic",
            ),
        ),
        (
            "Concealed GradientHijack",
            DefenseConfig(
                mode="concealed_hijack",
                target_rate=0.098,
                clean_conf_range=(0.20, 0.45),
                poison_conf_range=(0.40, 0.65),
                shift_mode="cyclic",
            ),
        ),
    ]

    ablation_results: Dict[str, Dict[str, Any]] = {}
    for name, cfg in ablation_configs:
        print(f"[benchmark] Running 5-seed ablation: {name}", flush=True)
        entry = {
            "instructor_baseline": summarize_condition(cfg, "instructor_baseline"),
            "youssef_T1_E30": summarize_condition(cfg, "youssef_T1_E30"),
            "adaptive_hard_only": summarize_condition(cfg, "adaptive_hard_only"),
        }
        if name in ("Full GradientHijack", "Concealed GradientHijack", "Baseline NoiseDefense"):
            entry["adaptive_filter_tau50"] = summarize_condition(cfg, "adaptive_filter_tau50")
        ablation_results[name] = entry

    # 3. Pareto Sweep (target_rate & clean_margin)
    print("[benchmark] Running 5-seed Pareto sweeps...", flush=True)
    pareto_rates = []
    for rate in [0.00, 0.02, 0.04, 0.06, 0.08, 0.098]:
        cfg = DefenseConfig(
            mode="gradient_hijack", target_rate=rate, flip_floor=0.999, clean_margin=0.002
        )
        pareto_rates.append(
            {
                "target_rate": rate,
                "baseline": summarize_condition(cfg, "instructor_baseline"),
                "youssef": summarize_condition(cfg, "youssef_T1_E30"),
            }
        )

    pareto_margins = []
    for margin in [0.002, 0.01, 0.05, 0.15, 0.30, 0.60]:
        cfg = DefenseConfig(
            mode="gradient_hijack", target_rate=0.098, flip_floor=0.999, clean_margin=margin
        )
        pareto_margins.append(
            {
                "clean_margin": margin,
                "baseline": summarize_condition(cfg, "instructor_baseline"),
                "youssef": summarize_condition(cfg, "youssef_T1_E30"),
            }
        )

    # 4. Batch Granularity & Sliding-Window B=1 Streaming Comparison
    print("[benchmark] Running batch granularity & Sliding-Window B=1 checks...", flush=True)
    full_cfg = DefenseConfig(
        mode="gradient_hijack", target_rate=0.098, flip_floor=0.999, clean_margin=0.002
    )
    sw_cfg = DefenseConfig(
        mode="sliding_window_hijack",
        target_rate=0.098,
        flip_floor=0.999,
        clean_margin=0.002,
        window_size=100,
    )
    batch_results = []
    for bsz in [500, 256, 64, 1]:
        batch_results.append(
            {
                "batch_size": bsz,
                "label": f"B={bsz}",
                "baseline": summarize_condition(full_cfg, "instructor_baseline", batch_size=bsz),
                "youssef": summarize_condition(full_cfg, "youssef_T1_E30", batch_size=bsz),
            }
        )
    batch_results.append(
        {
            "batch_size": 1,
            "label": "B=1 (SlidingWin)",
            "baseline": summarize_condition(sw_cfg, "instructor_baseline", batch_size=1),
            "youssef": summarize_condition(sw_cfg, "youssef_T1_E30", batch_size=1),
        }
    )

    # 5. Query Budget Scaling (Q = 250, 500, 1000)
    print("[benchmark] Running query budget scaling (Q=250, 500, 1000)...", flush=True)
    budget_scaling = []
    noise_cfg = DefenseConfig(mode="baseline", sigma=0.05, target_rate=0.09, flip_floor=0.9)
    for q_val in [250, 500, 1000]:
        budget_scaling.append(
            {
                "budget": q_val,
                "no_defense_T1": summarize_condition(None, "youssef_T1_E30", budget=q_val),
                "baseline_noise_T1": summarize_condition(noise_cfg, "youssef_T1_E30", budget=q_val),
                "gradient_hijack_T1": summarize_condition(full_cfg, "youssef_T1_E30", budget=q_val),
                "gradient_hijack_T4": summarize_condition(full_cfg, "instructor_baseline", budget=q_val),
            }
        )

    # 6. Confusion Shift Matrix (Seed 42 vs T1/E30)
    trial_yous = run_single_attack_trial(
        teacher, bench, full_cfg, attacks["youssef_T1_E30"], seed=42, batch_size=256
    )
    conf_mat = np.zeros((10, 10), dtype=int)
    for yt, ys in zip(trial_yous["y_teacher"], trial_yous["y_student"]):
        conf_mat[int(yt), int(ys)] += 1

    payload = {
        "seeds": seeds,
        "elapsed_seconds": round(time.time() - t0, 2),
        "ablation": ablation_results,
        "pareto_target_rate": pareto_rates,
        "pareto_clean_margin": pareto_margins,
        "batch_sensitivity": batch_results,
        "budget_scaling": budget_scaling,
        "confusion_matrix_youssef_seed42": conf_mat.tolist(),
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[benchmark] Completed 5-seed v2 study in {payload['elapsed_seconds']}s -> {output_path}", flush=True)
    return payload
