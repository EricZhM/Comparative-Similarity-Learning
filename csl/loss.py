from __future__ import annotations

import torch
import torch.nn.functional as F


def pair_similarity(probs_a: torch.Tensor, probs_b: torch.Tensor) -> torch.Tensor:
    return torch.sum(probs_a * probs_b, dim=1)


def soft_comparative_loss(
    q_high: torch.Tensor,
    q_low: torch.Tensor,
    rho_high: float,
    rho_low: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    q_high = q_high.clamp(eps, 1.0 - eps)
    q_low = q_low.clamp(eps, 1.0 - eps)
    target_high = torch.full_like(q_high, float(rho_high))
    target_low = torch.full_like(q_low, float(rho_low))
    loss_high = -(target_high * torch.log(q_high) + (1.0 - target_high) * torch.log(1.0 - q_high))
    loss_low = -(target_low * torch.log(q_low) + (1.0 - target_low) * torch.log(1.0 - q_low))
    return 0.5 * (loss_high.mean() + loss_low.mean())


def ranking_loss(q_high: torch.Tensor, q_low: torch.Tensor, tau: float) -> torch.Tensor:
    return -F.logsigmoid((q_high - q_low) / tau).mean()


def prior_loss(mean_probs: torch.Tensor, prior: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sum(mean_probs * (torch.log(mean_probs + eps) - torch.log(prior + eps)))


def entropy_loss(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return -torch.sum(probs * torch.log(probs + eps), dim=1).mean()
