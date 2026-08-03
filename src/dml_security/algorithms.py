from __future__ import annotations

from collections.abc import Callable

import torch

from .attacks import coordinate_median, model_replacement
from .data import FederatedDataset
from .metrics import consensus_error, evaluate, logistic_loss_and_grad
from .topology import communication_edges, spectral_gap


def _batch(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.randint(len(x), (batch_size,), generator=generator)
    return x[indices], y[indices]


def _record(
    history: list[dict[str, float | int | str]],
    algorithm: str,
    iteration: int,
    models: torch.Tensor,
    dataset: FederatedDataset,
    active_nodes: torch.Tensor | None,
    gap: float,
    edges: int,
) -> None:
    selected = models if active_nodes is None else models[active_nodes]
    mean_model = selected.mean(dim=0)
    loss, accuracy = evaluate(mean_model, dataset.test_x, dataset.test_y)
    history.append(
        {
            "algorithm": algorithm,
            "iteration": iteration,
            "test_loss": loss,
            "test_accuracy": accuracy,
            "consensus_error": consensus_error(models, active_nodes),
            "spectral_gap": gap,
            "communication_edges": edges,
        }
    )


def run_centralized_sgd(
    dataset: FederatedDataset,
    *,
    iterations: int,
    batch_size: int,
    learning_rate: float,
    lr_decay: float,
    eval_every: int,
    seed: int,
) -> list[dict[str, float | int | str]]:
    generator = torch.Generator().manual_seed(seed + 10_000)
    model = torch.zeros(dataset.parameter_dim)
    history: list[dict[str, float | int | str]] = []
    for iteration in range(iterations + 1):
        if iteration % eval_every == 0:
            loss, accuracy = evaluate(model, dataset.test_x, dataset.test_y)
            history.append(
                {
                    "algorithm": "Centralized SGD",
                    "iteration": iteration,
                    "test_loss": loss,
                    "test_accuracy": accuracy,
                    "consensus_error": 0.0,
                    "spectral_gap": 1.0,
                    "communication_edges": dataset.n_nodes,
                }
            )
        if iteration == iterations:
            break
        gradients = []
        for x, y in zip(dataset.train_x, dataset.train_y):
            bx, by = _batch(x, y, batch_size, generator)
            gradients.append(logistic_loss_and_grad(model, bx, by)[1])
        step_size = learning_rate / (1.0 + lr_decay * iteration)
        model -= step_size * torch.stack(gradients).mean(dim=0)
    return history


def run_dpsgd(
    dataset: FederatedDataset,
    mixing_matrix: torch.Tensor,
    *,
    iterations: int,
    batch_size: int,
    learning_rate: float,
    lr_decay: float,
    eval_every: int,
    seed: int,
    algorithm_name: str,
    n_byzantine: int = 0,
    attack_scale: float = 0.0,
    robust: bool = False,
) -> list[dict[str, float | int | str]]:
    generator = torch.Generator().manual_seed(seed + 20_000)
    models = torch.zeros((dataset.n_nodes, dataset.parameter_dim))
    attackers = torch.arange(dataset.n_nodes - n_byzantine, dataset.n_nodes)
    active_nodes = torch.arange(dataset.n_nodes - n_byzantine) if n_byzantine else None
    neighbor_mask = mixing_matrix > 0
    history: list[dict[str, float | int | str]] = []
    for iteration in range(iterations + 1):
        if iteration % eval_every == 0:
            _record(
                history,
                algorithm_name,
                iteration,
                models,
                dataset,
                active_nodes,
                spectral_gap(mixing_matrix),
                communication_edges(mixing_matrix),
            )
        if iteration == iterations:
            break
        gradients = []
        for node, (x, y) in enumerate(zip(dataset.train_x, dataset.train_y)):
            bx, by = _batch(x, y, batch_size, generator)
            gradients.append(logistic_loss_and_grad(models[node], bx, by)[1])
        messages = models
        if n_byzantine:
            messages = model_replacement(models, attackers, attack_scale)
        if robust:
            mixed = coordinate_median(messages, neighbor_mask)
        else:
            mixed = mixing_matrix @ messages
        step_size = learning_rate / (1.0 + lr_decay * iteration)
        models = mixed - step_size * torch.stack(gradients)
    return history


def run_sgp(
    dataset: FederatedDataset,
    push_matrix: torch.Tensor,
    *,
    iterations: int,
    batch_size: int,
    learning_rate: float,
    lr_decay: float,
    eval_every: int,
    seed: int,
) -> list[dict[str, float | int | str]]:
    generator = torch.Generator().manual_seed(seed + 30_000)
    numerators = torch.zeros((dataset.n_nodes, dataset.parameter_dim))
    weights = torch.ones((dataset.n_nodes, 1))
    history: list[dict[str, float | int | str]] = []
    for iteration in range(iterations + 1):
        models = numerators / weights
        if iteration % eval_every == 0:
            _record(
                history,
                "SGP (directed)",
                iteration,
                models,
                dataset,
                None,
                spectral_gap(push_matrix),
                communication_edges(push_matrix),
            )
        if iteration == iterations:
            break
        gradients = []
        for node, (x, y) in enumerate(zip(dataset.train_x, dataset.train_y)):
            bx, by = _batch(x, y, batch_size, generator)
            gradients.append(logistic_loss_and_grad(models[node], bx, by)[1])
        step_size = learning_rate / (1.0 + lr_decay * iteration)
        numerators = push_matrix @ (numerators - step_size * torch.stack(gradients))
        weights = push_matrix @ weights
    return history

