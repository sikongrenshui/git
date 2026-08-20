import torch

from dml_security.topology import (
    TopologySchedule,
    as_topology_schedule,
    complete_mixing,
    directed_push_matrix,
    exponential_mixing,
    ring_mixing,
    spectral_gap,
    time_varying_mixing,
    transmission_edges,
)


def test_undirected_matrices_are_doubly_stochastic() -> None:
    for builder in (ring_mixing, complete_mixing, exponential_mixing):
        matrix = builder(8)
        assert torch.allclose(matrix.sum(dim=0), torch.ones(8), atol=1e-6)
        assert torch.allclose(matrix.sum(dim=1), torch.ones(8), atol=1e-6)
        assert torch.all(matrix >= 0)


def test_push_matrix_is_column_stochastic_and_asymmetric() -> None:
    matrix = directed_push_matrix(8)
    assert torch.allclose(matrix.sum(dim=0), torch.ones(8), atol=1e-6)
    assert not torch.allclose(matrix, matrix.T)


def test_complete_graph_has_larger_gap_than_ring() -> None:
    assert spectral_gap(complete_mixing(8)) > spectral_gap(ring_mixing(8))


def test_time_varying_schedule_is_deterministic_and_cycles() -> None:
    schedule = time_varying_mixing(8)
    assert torch.equal(schedule.matrix_at(0), ring_mixing(8))
    assert torch.equal(schedule.matrix_at(1), exponential_mixing(8))
    assert torch.equal(schedule.matrix_at(2), ring_mixing(8))


def test_schedule_accepts_legacy_static_matrix_and_counts_network_edges() -> None:
    matrix = ring_mixing(8)
    schedule = as_topology_schedule(matrix)
    assert schedule.n_nodes == 8
    assert torch.equal(schedule.matrix_at(99), matrix)
    assert transmission_edges(matrix) == 16


def test_schedule_rejects_incompatible_matrices() -> None:
    try:
        TopologySchedule((ring_mixing(4), ring_mixing(5)))
    except ValueError as error:
        assert "same shape" in str(error)
    else:
        raise AssertionError("expected incompatible matrices to be rejected")
