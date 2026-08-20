from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Sequence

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


@dataclass(frozen=True)
class TopologySchedule:
    """A deterministic sequence of mixing matrices used by a simulator.

    Matrices are indexed by communication round and repeated cyclically.  This
    makes time-varying topologies reproducible without making the algorithms
    depend on a particular graph library.
    """

    matrices: tuple[torch.Tensor, ...]
    name: str = "time-varying"

    def __post_init__(self) -> None:
        if not self.matrices:
            raise ValueError("A topology schedule needs at least one matrix")
        shape = self.matrices[0].shape
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError("Mixing matrices must be square")
        if any(matrix.shape != shape for matrix in self.matrices):
            raise ValueError("All scheduled matrices must have the same shape")

    @property
    def n_nodes(self) -> int:
        return self.matrices[0].shape[0]

    def matrix_at(self, iteration: int) -> torch.Tensor:
        if iteration < 0:
            raise ValueError("iteration must be non-negative")
        return self.matrices[iteration % len(self.matrices)]


def time_varying_mixing(n_nodes: int) -> TopologySchedule:
    """Alternate ring and exponential mixing in a deterministic schedule."""
    return TopologySchedule((ring_mixing(n_nodes), exponential_mixing(n_nodes)))


def as_topology_schedule(
    topology: torch.Tensor | TopologySchedule | Sequence[torch.Tensor],
    *,
    name: str = "static",
) -> TopologySchedule:
    """Normalize legacy matrices and scheduled matrices to one interface."""
    if isinstance(topology, TopologySchedule):
        return topology
    if isinstance(topology, torch.Tensor):
        return TopologySchedule((topology,), name=name)
    return TopologySchedule(tuple(topology), name=name)


def spectral_gap(matrix: torch.Tensor) -> float:
    """Return 1 minus the second-largest singular value."""
    singular_values = torch.linalg.svdvals(matrix.double()).sort(descending=True).values
    return float(1.0 - singular_values[1])


def communication_edges(matrix: torch.Tensor) -> int:
    return int((matrix > 0).sum().item())


def transmission_edges(matrix: torch.Tensor) -> int:
    """Count inter-client messages, excluding local self-loop retention."""
    return int(((matrix > 0) & ~torch.eye(len(matrix), dtype=torch.bool)).sum().item())
