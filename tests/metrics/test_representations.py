from typing import Any

import jax
import jax.numpy as jnp
import pytest

from noisy_plasticity.metrics.extract_metrics import extract_representation_metrics


@pytest.fixture
def example_representations_erank() -> dict[str, Any]:
    dummy_1 = jnp.zeros((20, 100))
    dummy_2 = jnp.zeros((20, 100))

    # input 1 has erank 5
    for i in range(5):
        dummy_1 = dummy_1.at[i, i].set(1.0)

    # input 2 has erank 10
    for i in range(10):
        dummy_2 = dummy_2.at[i, i].set(1.0)

    stacked_dummy = jnp.stack([dummy_1, dummy_2], axis=0)

    return {
        "actor": {
            "input": dummy_1,
            "mlp_encoder": {
                "act_0": dummy_1,
                "act_1": jnp.stack([dummy_2, dummy_2], axis=0),  # number of samples should not affect erank
            },
            "representation": dummy_1,
        },
        "critic": {
            "input": stacked_dummy,
            "mlp_encoder": {
                "act_0": stacked_dummy,
                "act_1": stacked_dummy,
            },
            "representation": stacked_dummy,
        },
    }


def test_representation_metrics_erank(example_representations_erank):
    metrics = extract_representation_metrics(example_representations_erank)

    assert jnp.isclose(metrics["feat_erank_input_actor"], 5.0, rtol=1e-5)
    assert jnp.isclose(metrics["feat_erank_mlp_encoder_actor"], 7.5, rtol=1e-5)
    assert jnp.isclose(metrics["feat_erank_representation_actor"], 5.0, rtol=1e-5)

    assert jnp.isclose(metrics["feat_erank_input_critic"], 7.5, rtol=1e-5)
    assert jnp.isclose(metrics["feat_erank_mlp_encoder_critic"], 7.5, rtol=1e-5)
    assert jnp.isclose(metrics["feat_erank_representation_critic"], 7.5, rtol=1e-5)


@pytest.fixture
def example_representations_norm() -> dict[str, Any]:
    dummy_1 = jnp.ones((20, 100))
    dummy_1 = dummy_1.at[10:, :].set(3.0)

    dummy_2 = dummy_1 * 2

    stacked_dummy = jnp.stack([dummy_1, dummy_2], axis=0)

    return {
        "actor": {
            "input": dummy_1,
            "mlp_encoder": {
                "act_0": dummy_1,
                "act_1": dummy_2,
            },
            "representation": dummy_1,
        },
        "critic": {
            "input": stacked_dummy,
            "mlp_encoder": {
                "act_0": stacked_dummy,
                "act_1": stacked_dummy,
            },
            "representation": stacked_dummy,
        },
    }


def test_representation_metrics_norm(example_representations_norm):
    metrics = extract_representation_metrics(example_representations_norm)

    assert jnp.isclose(metrics["feat_norm_input_actor"], 20.0, rtol=1e-5)
    assert jnp.isclose(metrics["feat_norm_mlp_encoder_actor"], 30.0, rtol=1e-5)
    assert jnp.isclose(metrics["feat_norm_representation_actor"], 20.0, rtol=1e-5)

    assert jnp.isclose(metrics["feat_norm_input_critic"], 30.0, rtol=1e-5)
    assert jnp.isclose(metrics["feat_norm_mlp_encoder_critic"], 30.0, rtol=1e-5)
    assert jnp.isclose(metrics["feat_norm_representation_critic"], 30.0, rtol=1e-5)


@pytest.fixture
def example_representations_dormancy() -> dict[str, Any]:
    dummy_1 = jnp.ones((20, 100))
    dummy_1 = dummy_1.at[:, 0].set(0.001)  # 1% dormancy
    dummy_2 = dummy_1.at[:, 1].set(0.001)  # 2% dormancy

    stacked_dummy = jnp.stack([dummy_1, dummy_2], axis=0)

    return {
        "actor": {
            "input": dummy_1,
            "mlp_encoder": {
                "act_0": dummy_1,
                "act_1": jnp.concatenate([dummy_2, dummy_2], axis=1),  # wider layers should contribute more to dormancy
            },
            "representation": dummy_1,
        },
        "critic": {
            "input": stacked_dummy,
            "mlp_encoder": {
                "act_0": stacked_dummy,
                "act_1": stacked_dummy,
            },
            "representation": stacked_dummy,
        },
    }


def test_representation_dormancy(example_representations_dormancy):
    metrics = extract_representation_metrics(example_representations_dormancy, dorm_threshold=0.5)
    assert jnp.isclose(metrics["dormancy_actor"], 0.015, rtol=1e-5)
    assert jnp.isclose(metrics["dormancy_critic"], 0.015, rtol=1e-5)
