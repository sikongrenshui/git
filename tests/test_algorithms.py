from dml_security.algorithms import run_dpsgd, run_sgp
from dml_security.data import make_federated_binary_data
from dml_security.topology import directed_push_matrix, ring_mixing, time_varying_mixing
from dml_security.trace import TRACE_FIELDS


def _dataset():
    return make_federated_binary_data(
        seed=3,
        n_nodes=6,
        samples_per_node=100,
        test_samples_per_node=50,
        n_features=8,
        heterogeneity=0.8,
        label_noise=0.02,
    )


def test_dpsgd_reduces_loss_and_reaches_consensus() -> None:
    history = run_dpsgd(
        _dataset(),
        ring_mixing(6),
        iterations=120,
        batch_size=24,
        learning_rate=0.18,
        lr_decay=0.003,
        eval_every=20,
        seed=3,
        algorithm_name="test",
    )
    assert history[-1]["test_loss"] < history[0]["test_loss"]
    assert history[-1]["test_accuracy"] > 0.62
    assert history[-1]["consensus_error"] < 0.15


def test_sgp_reduces_loss() -> None:
    dataset = _dataset()
    history = run_sgp(
        dataset,
        directed_push_matrix(6),
        iterations=120,
        batch_size=24,
        learning_rate=0.16,
        lr_decay=0.003,
        eval_every=20,
        seed=3,
    )
    assert history[-1]["test_loss"] < history[0]["test_loss"]
    assert history[-1]["test_accuracy"] > 0.62


def test_decentralized_traces_have_uniform_observability_fields() -> None:
    dataset = _dataset()
    common = dict(
        iterations=4, batch_size=16, learning_rate=0.1, lr_decay=0.0,
        eval_every=2, seed=7,
    )
    dpsgd = run_dpsgd(dataset, time_varying_mixing(6), algorithm_name="time varying", **common)
    sgp = run_sgp(dataset, directed_push_matrix(6), **common)
    for history in (dpsgd, sgp):
        assert all(field in history[-1] for field in TRACE_FIELDS)
        assert history[0]["transmitted_bytes"] == 0
        assert history[-1]["transmitted_bytes"] > 0
        assert history[-1]["communication_edges"] > 0
        assert 0.0 <= history[-1]["worst_client_accuracy"] <= 1.0
