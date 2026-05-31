from __future__ import annotations

from dataclasses import dataclass


@dataclass
class KuramotoHyperparameters:
    """Default hyperparameters used by the scalar Kuramoto layer."""

    num_oscillators: int = 20
    global_coupling_strength: float = 1.0
    step_size: float = 1.0
    gamma_attraction_strength: float = 1.0
    fixed_alpha_during_training: bool = True
    fixed_alpha_value: float = 0.0


DEFAULT_KURAMOTO_HYPERPARAMETERS = KuramotoHyperparameters()
