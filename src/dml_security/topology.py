from __future__ import annotations

import math

import torch


def _validate_n(n_nodes: int) -> None:
    if n_nodes < 3:
        raise ValueError("At least three nodes are required")


def ring_mixing(n_nodes: int) -> torch.Tensor:
    """Symmetric, doubly stochastic ring matrix with self loops."""
    _validate_n(n_nodes)
    matrix = torch.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        matrix[i, i] = 1 / 3
        matrix[i, (i - 1) % n_nodes] = 1 / 3
        matrix[i, (i + 1) % n_nodes] = 1 / 3
    return matrix


def complete_mixing(n_nodes: int) -> torch.Tensor:
    _validate_n(n_nodes)
    return torch.full((n_nodes, n_nodes), 1.0 / n_nodes)


def exponential_mixing(n_nodes: int) -> torch.Tensor:
    """Metropolis matrix on a symmetric exponential graph."""
    _validate_n(n_nodes)
    adjacency = torch.zeros((n_nodes, n_nodes), dtype=torch.bool)
    offsets = {1}
    power = 1
    while power < n_nodes:
        offsets.add(power)
        power *= 2
    for i in range(n_nodes):
        for offset in offsets:
            adjacency[i, (i + offset) % n_nodes] = True
            adjacency[i, (i - offset) % n_nodes] = True
    adjacency.fill_diagonal_(False)
    degree = adjacency.sum(dim=1)
    matrix = torch.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        for j in range(n_nodes):
            if adjacency[i, j]:
                matrix[i, j] = 1.0 / (1.0 + max(int(degree[i]), int(degree[j])))
        matrix[i, i] = 1.0 - matrix[i].sum()
    return matrix


def directed_push_matrix(n_nodes: int) -> torch.Tensor:
    """Column-stochastic matrix: each node sends half to itself and successor."""
    _validate_n(n_nodes)
    matrix = torch.zeros((n_nodes, n_nodes))
    for sender in range(n_nodes):
        matrix[sender, sender] += 0.5
        matrix[(sender + 1) % n_nodes, sender] += 0.5
    return matrix


def spectral_gap(matrix: torch.Tensor) -> float:
    """Return 1 minus the second-largest singular value."""
    singular_values = torch.linalg.svdvals(matrix.double()).sort(descending=True).values
    return float(1.0 - singular_values[1])


def communication_edges(matrix: torch.Tensor) -> int:
    return int((matrix > 0).sum().item())

