# -*- coding: utf-8 -*-
"""Gradient-correctness and forward-sanity tests for diffsemi.forward."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)  # float64 so finite-difference reference is accurate

from diffsemi.forward import line_source, modal_1d, influence_2d, influence_matrix


def finite_diff_grad(f, x, eps=1e-6):
    """Central finite-difference gradient of a scalar function."""
    x = jnp.asarray(x)
    grad = jnp.zeros_like(x, dtype=float)
    for idx in np.ndindex(x.shape):
        xp = x.at[idx].add(eps)
        xm = x.at[idx].add(-eps)
        grad = grad.at[idx].set((f(xp) - f(xm)) / (2 * eps))
    return grad


def test_line_source_gradient():
    x = jnp.array([0.3, 0.8, 1.3, 1.8, 2.3])
    y_obs = jnp.array([0.4, 0.9, 1.4, 1.9, 2.4])
    t = jnp.logspace(-1.5, 1.0, 10)

    def loss(x):
        return jnp.sum(line_source(x, y_obs, t) ** 2)

    ad = jax.grad(loss)(x)
    fd = finite_diff_grad(loss, x)
    np.testing.assert_allclose(ad, fd, rtol=1e-3, atol=1e-4)


def test_modal_1d_linear_flow_slope():
    """Early-time slope of the 1D modal sum should be ~0.5 on a log-log plot."""
    t = jnp.logspace(-2, 2, 80)
    p = modal_1d(t, 1.0)
    m = np.polyfit(np.log(np.array(t[:20])), np.log(np.array(p[:20])), 1)[0]
    assert abs(m - 0.5) < 0.05, f"early-time slope {m} != 0.5"


def test_modal_1d_gradient():
    t = jnp.logspace(-1, 1, 20)

    def loss(eta):
        return jnp.sum(modal_1d(t, eta) ** 2)

    ad = jax.grad(loss)(1.0)
    fd = (loss(1.0 + 1e-6) - loss(1.0 - 1e-6)) / (2e-6)
    np.testing.assert_allclose(ad, fd, rtol=1e-3, atol=1e-4)


def test_influence_2d_gradient():
    def loss(pos):
        return influence_2d(pos) ** 2

    pos = jnp.array([0.4, 0.4])
    ad = jax.grad(loss)(pos)
    fd = finite_diff_grad(loss, pos)
    np.testing.assert_allclose(ad, fd, rtol=1e-3, atol=1e-5)


def test_influence_matrix_shape_and_gradient():
    pos = jnp.array([[0.3, 0.3], [0.7, 0.7], [0.5, 0.2]])
    A = influence_matrix(pos)
    assert A.shape == (3, 3)

    def loss(p):
        return jnp.sum(influence_matrix(p) ** 2)

    ad = jax.grad(loss)(pos)
    fd = finite_diff_grad(loss, pos)
    np.testing.assert_allclose(ad, fd, rtol=1e-3, atol=1e-5)


def test_well_center_has_minimum_drawdown():
    """The influence (drawdown) is minimised at the reservoir centre."""
    g_center = influence_2d(jnp.array([0.5, 0.5]))
    g_corner = influence_2d(jnp.array([0.1, 0.1]))
    assert g_center < g_corner


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
