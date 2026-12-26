"""DistillGuard: Output-Perturbation Security Gateway Against Black-Box Model Distillation."""

from distillguard.strategies import (
    AdaptiveEntropyDefense,
    BaselineNoiseDefense,
    ConcealedHijackDefense,
    DefenseConfig,
    GradientHijackDefense,
    NoiseDefense,
    ProbabilityRoundingDefense,
    SlidingWindowHijackDefense,
    create_defense,
)
from distillguard.proxy_gateway import APISecurityGateway, AuditSnapshot
from distillguard.security_audit import (
    check_package_metadata,
    run_static_security_scan,
    verify_runtime_contracts,
)

__version__ = "1.0.0"
__author__ = "Aleksei Serdiuk"
__license__ = "MIT"

__all__ = [
    "DefenseConfig",
    "GradientHijackDefense",
    "ConcealedHijackDefense",
    "SlidingWindowHijackDefense",
    "AdaptiveEntropyDefense",
    "ProbabilityRoundingDefense",
    "BaselineNoiseDefense",
    "NoiseDefense",
    "create_defense",
    "APISecurityGateway",
    "AuditSnapshot",
    "check_package_metadata",
    "run_static_security_scan",
    "verify_runtime_contracts",
]
