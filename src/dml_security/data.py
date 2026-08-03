from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class FederatedDataset:
    train_x: list[torch.Tensor]
    train_y: list[torch.Tensor]
    test_x: torch.Tensor
    test_y: torch.Tensor
    true_parameter: torch.Tensor

    @property
    def n_nodes(self) -> int:
        return len(self.train_x)

    @property
    def parameter_dim(self) -> int:
        return self.train_x[0].shape[1] + 1


def _sample_node(
    generator: torch.Generator,
    n_samples: int,
    node_id: int,
    n_nodes: int,
    n_features: int,
    heterogeneity: float,
    label_noise: float,
    true_parameter: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    direction = torch.zeros(n_features)
    direction[node_id % n_features] = 1.0
    direction[(node_id * 3 + 1) % n_features] -= 0.55
    centered_id = (node_id - (n_nodes - 1) / 2) / max(n_nodes - 1, 1)
    feature_shift = heterogeneity * centered_id * direction
    x = torch.randn((n_samples, n_features), generator=generator) + feature_shift
    logits = x @ true_parameter[:-1] + true_parameter[-1]
    probabilities = torch.sigmoid(logits)
    y = torch.bernoulli(probabilities, generator=generator)
    if label_noise > 0:
        flips = torch.rand(n_samples, generator=generator) < label_noise
        y = torch.where(flips, 1.0 - y, y)
    return x.float(), y.float()


def make_federated_binary_data(
    *,
    seed: int,
    n_nodes: int,
    samples_per_node: int,
    test_samples_per_node: int,
    n_features: int,
    heterogeneity: float,
    label_noise: float,
) -> FederatedDataset:
    """Create deterministic non-IID logistic-regression data.

    Every node shares the same conditional model P(y|x) but observes a shifted
    feature distribution. This isolates covariate heterogeneity while preserving
    a well-defined global optimum.
    """
    if n_nodes < 3:
        raise ValueError("n_nodes must be at least 3")
    generator = torch.Generator().manual_seed(seed)
    true_parameter = torch.randn(n_features + 1, generator=generator)
    true_parameter[:-1] /= true_parameter[:-1].norm().clamp_min(1e-12)
    true_parameter[-1] = -0.15
    train_x: list[torch.Tensor] = []
    train_y: list[torch.Tensor] = []
    test_parts_x: list[torch.Tensor] = []
    test_parts_y: list[torch.Tensor] = []
    for node_id in range(n_nodes):
        x, y = _sample_node(
            generator,
            samples_per_node,
            node_id,
            n_nodes,
            n_features,
            heterogeneity,
            label_noise,
            true_parameter,
        )
        tx, ty = _sample_node(
            generator,
            test_samples_per_node,
            node_id,
            n_nodes,
            n_features,
            heterogeneity,
            label_noise,
            true_parameter,
        )
        train_x.append(x)
        train_y.append(y)
        test_parts_x.append(tx)
        test_parts_y.append(ty)
    return FederatedDataset(
        train_x=train_x,
        train_y=train_y,
        test_x=torch.cat(test_parts_x),
        test_y=torch.cat(test_parts_y),
        true_parameter=true_parameter,
    )


def make_breast_cancer_federated(
    *, seed: int, n_nodes: int = 8, test_size: float = 0.2
) -> FederatedDataset:
    """Create a deterministic, non-IID partition of a real binary dataset.

    The training data are sorted jointly by class and the first standardized
    feature, cut into two shards per node, then assigned after a seeded shuffle.
    This classic shard construction creates label/feature skew without leaking
    test examples into preprocessing or local training.
    """
    if n_nodes < 2:
        raise ValueError("n_nodes must be at least 2")
    raw = load_breast_cancer()
    x_train, x_test, y_train, y_test = train_test_split(
        raw.data,
        raw.target,
        test_size=test_size,
        random_state=seed,
        stratify=raw.target,
    )
    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)

    order = np.lexsort((x_train[:, 0], y_train))
    shards = list(np.array_split(order, n_nodes * 2))
    rng = np.random.default_rng(seed + 91_337)
    rng.shuffle(shards)
    train_x: list[torch.Tensor] = []
    train_y: list[torch.Tensor] = []
    for node in range(n_nodes):
        indices = np.concatenate(shards[2 * node : 2 * node + 2])
        train_x.append(torch.from_numpy(x_train[indices]))
        train_y.append(torch.from_numpy(y_train[indices].astype(np.float32)))

    return FederatedDataset(
        train_x=train_x,
        train_y=train_y,
        test_x=torch.from_numpy(x_test),
        test_y=torch.from_numpy(y_test.astype(np.float32)),
        true_parameter=torch.zeros(x_train.shape[1] + 1),
    )
