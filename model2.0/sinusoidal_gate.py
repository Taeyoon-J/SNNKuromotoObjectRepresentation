from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class SinusoidalGate(nn.Module):
    """
    Bridge from oscillator states to SNN input modulation.

    The gate reads a delayed scalar theta state and returns a value in [0, 1].
    """

    def __init__(self, delay: int = 2) -> None:
        super().__init__()
        self.delay = delay

    def rythmic_gating(
        self,
        theta_history: List[torch.Tensor],
        theta_current: torch.Tensor,
    ) -> torch.Tensor:
        """Build the rhythmic gate from delayed theta history."""
        if theta_history:
            delayed_idx = max(0, len(theta_history) - int(self.delay))
            theta_delayed = theta_history[delayed_idx]
        else:
            theta_delayed = theta_current
        return 0.5 * (1.0 + torch.sin(theta_delayed))

    def sinusoidal_gating(
        self,
        theta_history: List[torch.Tensor],
        theta_current: torch.Tensor,
        gamma_current: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Modulate gamma(t) by the rhythmic gate."""
        if gamma_current is None:
            raise ValueError("gamma_current must be provided for sinusoidal_gating")
        return self.rythmic_gating(theta_history, theta_current) * gamma_current

