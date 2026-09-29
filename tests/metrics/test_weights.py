import pytest
from typing import Any

import jax
import jax.numpy as jnp

from noisy_plasticity.metrics.extract_metrics import extract_weight_metrics, extract_vector_norms


@pytest.fixture
def example_erank_sigmax_nets() -> dict[str, Any]:
    dummy_1 = jnp.zeros((20, 100))
    dummy_2 = jnp.zeros((20, 100))

    # input 1 has erank 5
    for i in range(5):
        dummy_1 = dummy_1.at[i, i].set(1.0)

    # input 2 has erank 10
    for i in range(10):
        dummy_2 = dummy_2.at[i, i].set(1.0)
    dummy_2 = 2 * dummy_2  # scaling should not affect erank but should affect sigmax

    stacked_dummy_1 = jnp.stack([dummy_1, dummy_2], axis=0)
    stacked_dummy_2 = jnp.stack([dummy_1, dummy_2], axis=0) * 2  # scale sigmax by factor of 2

    return {
        "actor": {
            "mlp_encoder": {
                "fc_0": {
                    "kernel": dummy_1,
                    "bias": jnp.zeros((100,)),
                },
                "fc_1": {
                    "kernel": jnp.concatenate([dummy_2, dummy_2], axis=1) / jnp.sqrt(2),  # number of samples should not affect erank
                    "bias": jnp.zeros((100,)),
                },
            },
            "out_mean": {
                "kernel": dummy_1,
                "bias": jnp.zeros((100,)),
            },
            "out_logstd": {
                "kernel": dummy_2,
                "bias": jnp.zeros((100,)),
            },
        },
        "critic": {
            "mlp_encoder": {
                "fc_0": {
                    "kernel": stacked_dummy_1,
                    "bias": jnp.zeros((100,)),
                },
                "fc_1": {
                    "kernel": stacked_dummy_2,
                    "bias": jnp.zeros((100,)),
                },
            },
            "out_mean": {
                "kernel": stacked_dummy_1,
                "bias": jnp.zeros((100,)),
            },
            "out_logstd": {
                "kernel": stacked_dummy_2,
                "bias": jnp.zeros((100,)),
            },
        },
    }


def test_erank_sigmax(example_erank_sigmax_nets):
    actor_params = example_erank_sigmax_nets["actor"]
    critic_params = example_erank_sigmax_nets["critic"]
    metrics = extract_weight_metrics(actor_params=actor_params, critic_params=critic_params)
    assert jnp.isclose(metrics["weight_erank_mlp_encoder_actor"], 7.5, rtol=1e-5)
    assert jnp.isclose(metrics["weight_sigmax_mlp_encoder_actor"], 1.5, rtol=1e-5)
    assert jnp.isclose(metrics["weight_erank_mlp_encoder_critic"], 7.5, rtol=1e-5)
    assert jnp.isclose(metrics["weight_sigmax_mlp_encoder_critic"], 2.25, rtol=1e-5)

    assert "weight_erank_out_mean_actor" not in metrics  # out layers should be excluded from erank computations
    assert "weight_erank_out_logstd_actor" not in metrics


def make_example_weights(simulate_scan: bool) -> dict[str, Any]:
    # weight matrices of shape (in_features, out_features)
    dummy_1 = jnp.ones((100, 25))
    dummy_2 = jnp.ones((100, 75)) * 2

    stacked_dummy_1 = jnp.stack([dummy_1, 3 * dummy_1], axis=0)  # avg weight norm: 20
    stacked_dummy_2 = jnp.stack([dummy_2, 3 * dummy_2], axis=0)  # avg weight norm: 40

    # add dummy leading matrix that should not influence norms but should be sliced out for gradient norms
    if simulate_scan:
        dummy_1 = jnp.stack([jnp.zeros_like(dummy_1), dummy_1], axis=0)
        dummy_2 = jnp.stack([jnp.zeros_like(dummy_2), dummy_2], axis=0)
        stacked_dummy_1 = jnp.stack([jnp.zeros_like(stacked_dummy_1), stacked_dummy_1], axis=0)
        stacked_dummy_2 = jnp.stack([jnp.zeros_like(stacked_dummy_2), stacked_dummy_2], axis=0)

    return {
        "actor": {
            "mlp_encoder": {
                "fc_0": {
                    "kernel": dummy_1,
                    "bias": jnp.zeros((50,)),
                },
                "fc_1": {
                    "kernel": dummy_2,
                    "bias": jnp.zeros((100,)),
                },
            },
            "out_mean": {
                "kernel": dummy_1,
                "bias": jnp.zeros((50,)),
            },
            "out_logstd": {
                "kernel": dummy_2,
                "bias": jnp.zeros((100,)),
            },
        },
        "critic": {
            "mlp_encoder": {
                "fc_0": {
                    "kernel": stacked_dummy_1,
                    "bias": jnp.zeros((50,)),
                },
                "fc_1": {
                    "kernel": stacked_dummy_2,
                    "bias": jnp.zeros((100,)),
                },
            },
            "out_mean": {
                "kernel": stacked_dummy_1,
                "bias": jnp.zeros((50,)),
            },
            "out_logstd": {
                "kernel": stacked_dummy_2,
                "bias": jnp.zeros((100,)),
            },
        },
    }


@pytest.fixture
def example_weight_norms_nets() -> dict[str, Any]:
    return make_example_weights(simulate_scan=False)


def test_weight_norms(example_weight_norms_nets):
    actor_params = example_weight_norms_nets["actor"]
    critic_params = example_weight_norms_nets["critic"]
    metrics = extract_weight_metrics(actor_params=actor_params, critic_params=critic_params)

    assert jnp.isclose(metrics["weight_norm_mlp_encoder_actor"], 17.5, rtol=1e-5)
    assert jnp.isclose(metrics["weight_norm_out_actor"], 17.5, rtol=1e-5)
    assert jnp.isclose(metrics["weight_norm_mlp_encoder_critic"], 35.0, rtol=1e-5)
    assert jnp.isclose(metrics["weight_norm_out_critic"], 35.0, rtol=1e-5)


@pytest.fixture
def example_grad_norms_nets() -> dict[str, Any]:
    return make_example_weights(simulate_scan=True)


def test_gradient_norms(example_grad_norms_nets):
    actor_params = example_grad_norms_nets["actor"]
    critic_params = example_grad_norms_nets["critic"]
    metrics = extract_vector_norms(typ="grad", critic_params=critic_params, actor_params=actor_params, slice=True)

    assert jnp.isclose(metrics["grad_norm_mlp_encoder_actor"], 17.5, rtol=1e-5)
    assert jnp.isclose(metrics["grad_norm_out_actor"], 17.5, rtol=1e-5)
    assert jnp.isclose(metrics["grad_norm_mlp_encoder_critic"], 35.0, rtol=1e-5)
    assert jnp.isclose(metrics["grad_norm_out_critic"], 35.0, rtol=1e-5)
