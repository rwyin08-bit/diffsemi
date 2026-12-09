# -*- coding: utf-8 -*-
"""Reproducible benchmark: exact-gradient (L-BFGS + JAX AD) vs derivative-free (Nelder-Mead).

The speedup grows with the number of parameters N because derivative-free
methods suffer the curse of dimensionality while a reverse-mode gradient does
not. Run with ``python examples/benchmark.py``.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)


def count_method(N, seed=0, nm_maxiter=8000):
    """Well-posed N-parameter nonlinear regression: p = A x^3, A full-rank."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N, N)) / np.sqrt(N) + 2 * np.eye(N)
    x_true = jnp.array(rng.uniform(0.3, 1.5, N))
    p_obs = A @ (x_true ** 3) * (1 + rng.normal(0, 0.02, N))

    def loss(x):
        return 0.5 * jnp.sum((A @ (x ** 3) - p_obs) ** 2)

    g = jit(grad(loss))

    n_grad = [0]
    def obj_grad(xn):
        n_grad[0] += 1
        x = jnp.array(xn)
        return float(loss(x)), np.array(g(x))

    minimize(obj_grad, np.full(N, 1.0), jac=True, method="L-BFGS-B",
             options={"maxiter": 500, "gtol": 1e-10})

    n_nm = [0]
    def obj_nm(xn):
        n_nm[0] += 1
        return float(loss(jnp.array(xn)))

    minimize(obj_nm, np.full(N, 1.0), method="Nelder-Mead",
             options={"maxiter": nm_maxiter, "xatol": 1e-5, "fatol": 1e-5})

    return n_grad[0], n_nm[0]


if __name__ == "__main__":
    print(f"{'N':>3}  {'gradient':>8}  {'derivative-free':>15}  {'speedup':>8}")
    for N in (5, 10, 15):
        ng, nn = count_method(N)
        print(f"{N:>3}  {ng:>8}  {nn:>15}  {nn / max(ng, 1):>7.0f}x")
