import torch

from dml_security.topology import (
    complete_mixing,
    directed_push_matrix,
    exponential_mixing,
    ring_mixing,
    spectral_gap,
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

