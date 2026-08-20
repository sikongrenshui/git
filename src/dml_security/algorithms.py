from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

import torch

from .attacks import aggregate_messages, apply_attack
from .data import FederatedDataset
from .metrics import consensus_error, evaluate, logistic_loss_and_grad
from .topology import TopologySchedule, as_topology_schedule, spectral_gap, transmission_edges
from .trace import trace_record


def _batch(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.randint(len(x), (batch_size,), generator=generator)
    return x[indices], y[indices]


def _client_private_gradient(
    parameter: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    clipping_norm: float,
    noise_multiplier: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Per-example clipped logistic gradients plus client-side Gaussian noise."""
    logits = x @ parameter[:-1] + parameter[-1]
    residual = torch.sigmoid(logits) - y
    per_example = torch.cat((residual[:, None] * x, residual[:, None]), dim=1)
    factors = (clipping_norm / per_example.norm(dim=1).clamp_min(1e-12)).clamp(max=1.0)
    result = (per_example * factors[:, None]).mean(dim=0)
    if noise_multiplier:
        result += torch.randn(result.shape, generator=generator, dtype=result.dtype) * (noise_multiplier * clipping_norm / len(x))
    return result


def _epsilon_estimate(steps: int, sample_rate: float, noise_multiplier: float, delta: float) -> float | None:
    """Analytical approximation only; this is not a formal Opacus accountant."""
    if noise_multiplier <= 0:
        return None
    return float(sample_rate * torch.sqrt(torch.tensor(2.0 * steps * torch.log(torch.tensor(1.0 / delta)))) / noise_multiplier + steps * sample_rate**2 / noise_multiplier**2)


def _rho_statistics(mixing_matrix: torch.Tensor, attackers: torch.Tensor) -> tuple[float, float]:
    attacker_set = set(attackers.tolist())
    rhos = []
    for receiver in range(len(mixing_matrix)):
        if receiver in attacker_set:
            continue
        neighbours = mixing_matrix[receiver] > 0
        rhos.append(float(neighbours[attackers].sum() / neighbours.sum()))
    return (max(rhos), sum(rhos) / len(rhos)) if rhos else (0.0, 0.0)


def _record(
    history: list[dict[str, float | int | str]],
    algorithm: str,
    iteration: int,
    models: torch.Tensor,
    dataset: FederatedDataset,
    active_nodes: torch.Tensor | None,
    mixing_matrix: torch.Tensor,
    transmitted_bytes: int,
    latency_ms: float,
    started_at: float,
    *,
    attack: str = "none",
    defense: str = "mean",
    max_rho_i: float = 0.0,
    mean_rho_i: float = 0.0,
    attack_message_shift_l2: float = 0.0,
    clipping_norm: float | None = None,
    noise_multiplier: float = 0.0,
    epsilon: float | None = None,
    delta: float | None = None,
) -> None:
    selected = models if active_nodes is None else models[active_nodes]
    mean_model = selected.mean(dim=0)
    loss, accuracy = evaluate(mean_model, dataset.test_x, dataset.test_y)
    worst_accuracy = min(
        evaluate(model, dataset.test_x, dataset.test_y)[1] for model in selected
    )
    history.append(
        trace_record(
            {
                "algorithm": algorithm, "iteration": iteration, "spectral_gap": spectral_gap(mixing_matrix),
                "attack": attack, "defense": defense, "max_rho_i": max_rho_i, "mean_rho_i": mean_rho_i,
                "attack_message_shift_l2": attack_message_shift_l2,
                "clipping_norm": clipping_norm, "noise_multiplier": noise_multiplier,
                "epsilon": epsilon, "delta": delta,
            },
            loss=loss,
            accuracy=accuracy,
            consensus_error=consensus_error(models, active_nodes),
            worst_client_accuracy=worst_accuracy,
            communication_edges=transmission_edges(mixing_matrix),
            transmitted_bytes=transmitted_bytes,
            latency_ms=latency_ms,
            wall_clock_seconds=perf_counter() - started_at,
        )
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
    started_at = perf_counter()
    model = torch.zeros(dataset.parameter_dim)
    history: list[dict[str, float | int | str]] = []
    for iteration in range(iterations + 1):
        if iteration % eval_every == 0:
            loss, accuracy = evaluate(model, dataset.test_x, dataset.test_y)
            history.append(
                trace_record(
                    {"algorithm": "Centralized SGD", "iteration": iteration, "spectral_gap": 1.0},
                    loss=loss,
                    accuracy=accuracy,
                    consensus_error=0.0,
                    worst_client_accuracy=accuracy,
                    communication_edges=0,
                    transmitted_bytes=0,
                    latency_ms=0.0,
                    wall_clock_seconds=perf_counter() - started_at,
                )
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
    mixing_matrix: torch.Tensor | TopologySchedule,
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
    communication_latency_ms: float = 0.1,
) -> list[dict[str, float | int | str]]:
    generator = torch.Generator().manual_seed(seed + 20_000)
    models = torch.zeros((dataset.n_nodes, dataset.parameter_dim))
    attackers = torch.arange(dataset.n_nodes - n_byzantine, dataset.n_nodes)
    active_nodes = torch.arange(dataset.n_nodes - n_byzantine) if n_byzantine else None
    schedule = as_topology_schedule(mixing_matrix, name=algorithm_name)
    if schedule.n_nodes != dataset.n_nodes:
        raise ValueError("Topology and dataset must have the same number of nodes")
    history: list[dict[str, float | int | str]] = []
    transmitted_bytes = 0
    latency_ms = 0.0
    message_bytes = models[0].numel() * models.element_size()
    started_at = perf_counter()
    for iteration in range(iterations + 1):
        current_matrix = schedule.matrix_at(iteration)
        if iteration % eval_every == 0:
            _record(
                history,
                algorithm_name,
                iteration,
                models,
                dataset,
                active_nodes,
                current_matrix,
                transmitted_bytes,
                latency_ms,
                started_at,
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
            neighbor_mask = current_matrix > 0
            mixed = coordinate_median(messages, neighbor_mask)
        else:
            mixed = current_matrix @ messages
        step_size = learning_rate / (1.0 + lr_decay * iteration)
        models = mixed - step_size * torch.stack(gradients)
        round_edges = transmission_edges(current_matrix)
        transmitted_bytes += round_edges * message_bytes
        latency_ms += round_edges * communication_latency_ms
    return history


def run_sgp(
    dataset: FederatedDataset,
    push_matrix: torch.Tensor | TopologySchedule,
    *,
    iterations: int,
    batch_size: int,
    learning_rate: float,
    lr_decay: float,
    eval_every: int,
    seed: int,
    communication_latency_ms: float = 0.1,
) -> list[dict[str, float | int | str]]:
    generator = torch.Generator().manual_seed(seed + 30_000)
    numerators = torch.zeros((dataset.n_nodes, dataset.parameter_dim))
    weights = torch.ones((dataset.n_nodes, 1))
    schedule = as_topology_schedule(push_matrix, name="directed")
    if schedule.n_nodes != dataset.n_nodes:
        raise ValueError("Topology and dataset must have the same number of nodes")
    history: list[dict[str, float | int | str]] = []
    transmitted_bytes = 0
    latency_ms = 0.0
    # Push-sum sends both the numerator vector and scalar normalization weight.
    message_bytes = (numerators[0].numel() + weights[0].numel()) * numerators.element_size()
    started_at = perf_counter()
    for iteration in range(iterations + 1):
        models = numerators / weights
        current_matrix = schedule.matrix_at(iteration)
        if iteration % eval_every == 0:
            _record(
                history,
                "SGP (directed)",
                iteration,
                models,
                dataset,
                None,
                current_matrix,
                transmitted_bytes,
                latency_ms,
                started_at,
            )
        if iteration == iterations:
            break
        gradients = []
        for node, (x, y) in enumerate(zip(dataset.train_x, dataset.train_y)):
            bx, by = _batch(x, y, batch_size, generator)
            gradients.append(logistic_loss_and_grad(models[node], bx, by)[1])
        step_size = learning_rate / (1.0 + lr_decay * iteration)
        numerators = current_matrix @ (numerators - step_size * torch.stack(gradients))
        weights = current_matrix @ weights
        round_edges = transmission_edges(current_matrix)
        transmitted_bytes += round_edges * message_bytes
        latency_ms += round_edges * communication_latency_ms
    return history
