import torch

from dml_security.data import make_breast_cancer_federated


def test_real_data_partition_is_deterministic_and_leak_free() -> None:
    first = make_breast_cancer_federated(seed=11, n_nodes=8)
    second = make_breast_cancer_federated(seed=11, n_nodes=8)
    assert first.n_nodes == 8
    assert sum(len(x) for x in first.train_x) + len(first.test_x) == 569
    assert all(len(x) > 0 for x in first.train_x)
    assert torch.equal(first.train_x[0], second.train_x[0])
    assert torch.equal(first.test_y, second.test_y)
