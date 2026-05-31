from __future__ import annotations

import torch
import torch.nn as nn


class KuramotoLayer(nn.Module):
    """
    Graph-aware scalar Kuramoto dynamics.

    Each oscillator is one scalar phase value. The update is:

        theta_i(t) = theta_i(t-1)
            + eta * kappa_i * (gamma_i(t) - theta_i(t-1))
            + eta * K / H * sum_j A_ij sin(theta_j(t-1) - theta_i(t-1) - alpha_ij)
    """

    def __init__(
        self,
        num_oscillators: int,
        global_coupling_strength: float = 1.0,
        step_size: float = 1.0,
        gamma_attraction_strength: float = 1.0,
        fixed_alpha_during_training: bool = True,
        fixed_alpha_value: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_oscillators = num_oscillators
        self.global_coupling_strength = global_coupling_strength
        self.step_size = step_size
        self.gamma_attraction_strength = gamma_attraction_strength
        self.fixed_alpha_during_training = fixed_alpha_during_training
        self.fixed_alpha_value = fixed_alpha_value
        self.kappa = nn.Parameter(
            torch.full((num_oscillators,), float(gamma_attraction_strength))
        )

    def forward(
        self,
        theta_prev: torch.Tensor,
        gamma_current: torch.Tensor,
        theta_connectivity_weight: torch.Tensor,
        alpha_t: torch.Tensor,
    ) -> torch.Tensor:
        coupling_term = self.compute_coupling_term(theta_prev, theta_connectivity_weight, alpha_t)
        drive_term = self.kappa.view(1, self.num_oscillators) * (gamma_current - theta_prev)
        return theta_prev + self.step_size * (drive_term + coupling_term)

    def compute_coupling_term(
        self,
        theta_prev: torch.Tensor,
        theta_connectivity_weight: torch.Tensor,
        alpha_t: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Kuramoto coupling from fixed [B, N, N] matrices."""
        if float(self.global_coupling_strength) == 0.0:
            return torch.zeros_like(theta_prev)

        _, num_oscillators = theta_prev.shape
        theta_i = theta_prev.unsqueeze(2)
        theta_j = theta_prev.unsqueeze(1)

        if self.training and self.fixed_alpha_during_training:
            alpha = torch.full_like(alpha_t, float(self.fixed_alpha_value))
        else:
            alpha = alpha_t

        phase_term = torch.sin(theta_j - theta_i - alpha)
        return (self.global_coupling_strength / float(num_oscillators)) * torch.sum(
            theta_connectivity_weight * phase_term,
            dim=2,
        )
