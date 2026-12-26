# DistillGuard

**DistillGuard** is an installable open-source Python security toolkit and black-box API output-perturbation proxy designed to defend machine learning prediction APIs against knowledge-distillation model extraction attacks under strict label-error constraints ($\text{LER} \le 10\%$).

Developed by **Aleksei Serdiuk** (`aleksejserduk1@gmail.com`, Student ID `3820269051`, School of Cyberspace Science and Technology, Beijing Institute of Technology).

## Core Features

1. **Multi-Strategy Output Defense Engine (`distillguard/strategies.py`)**
   - `GradientHijackDefense`: Asymmetric two-tier protection combining KL entropy flattening on clean queries ($90.2\%$, $p_{\text{top}}=0.102$) with confidence-ranked cyclic misinformation $(c+1)\pmod{C}$ at $p_{\text{poison}}=0.999$ on $9.8\%$ of queries.
   - `ConcealedHijackDefense`: Stochastic overlapping confidence sampling ($[0.20, 0.45]$ vs. $[0.40, 0.65]$) to eliminate bimodal separability against adaptive threshold filtering.
   - `SlidingWindowHijackDefense`: Rolling confidence-quantile tracker for online single-query ($B=1$) API arrivals.
   - `AdaptiveEntropyDefense`, `ProbabilityRoundingDefense`, and `BaselineNoiseDefense`.
2. **Black-Box API Security Gateway (`distillguard/proxy_gateway.py`)**
   - Drop-in middleware enforcing query budgets, probability normalization, $\arg\max$ label consistency, bimodal gap telemetry, and JSON session audit exports.
3. **Static & Runtime Security Auditor (`distillguard/security_audit.py`)**
   - Automated AST scanner verifying zero covert network calls or dynamic execution (`eval`/`exec`/`subprocess`), packaging verification, and 8-point runtime contract checks.
4. **Statistical Diagnostics & 5-Seed Benchmark (`distillguard/diagnostics.py`, `distillguard/benchmark.py`)**
   - Evaluates paired extraction attacks, adaptive threshold filtering, sliding-window streaming, Pareto trade-offs, and query budget scaling with 95% confidence intervals.

## Quick Start

```bash
pip install -e .

# Run unit tests & AST security audit
python -m unittest discover -s tests -v
python -m distillguard.cli audit

# Run interactive API proxy simulation
python -m distillguard.cli defend-demo --mode concealed_hijack --queries 500
```

## License

MIT License (see `LICENSE`). Third-party dependencies: NumPy (BSD 3-Clause), PyTorch (Modified BSD), Scikit-Learn (BSD 3-Clause).
