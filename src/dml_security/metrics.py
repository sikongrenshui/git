from __future__ import annotations

import torch
import torch.nn.functional as functional


def logistic_loss_and_grad(
    parameter: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    weights, bias = parameter[:-1], parameter[-1]
    logits = x @ weights + bias
    loss = functional.binary_cross_entropy_with_logits(logits, y)
    residual = torch.sigmoid(logits) - y
    gradient = torch.cat(((x.T @ residual) / len(x), residual.mean().view(1)))
    return loss, gradient


def evaluate(parameter: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    logits = x @ parameter[:-1] + parameter[-1]
    loss = functional.binary_cross_entropy_with_logits(logits, y)
    predictions = (logits >= 0).float()
    accuracy = (predictions == y).float().mean()
    return float(loss), float(accuracy)


def consensus_error(models: torch.Tensor, active_nodes: torch.Tensor | None = None) -> float:
    selected = models if active_nodes is None else models[active_nodes]
    center = selected.mean(dim=0, keepdim=True)
    return float(torch.sqrt(torch.mean(torch.sum((selected - center) ** 2, dim=1))))

