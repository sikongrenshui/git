from __future__ import annotations

import torch


def model_replacement(messages: torch.Tensor, attackers: torch.Tensor, scale: float) -> torch.Tensor:
    """Byzantine nodes transmit an amplified sign-flipped model."""
    attacked = messages.clone()
    attacked[attackers] = -scale * attacked[attackers]
    return attacked


def coordinate_median(messages: torch.Tensor, neighbor_mask: torch.Tensor) -> torch.Tensor:
    """Coordinate-wise median over each receiver's incoming neighborhood."""
    outputs = []
    for receiver in range(len(messages)):
        neighbor_values = messages[neighbor_mask[receiver]]
        outputs.append(neighbor_values.median(dim=0).values)
    return torch.stack(outputs)

