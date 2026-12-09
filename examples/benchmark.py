# -*- coding: utf-8 -*-
"""Reproducible benchmark: gradient-based (L-BFGS + JAX autodiff) vs derivative-free (Nelder-Mead)."""
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit
from scipy.optimize import minimize

from diffsemi.forward import influence_2d, line_source, influence_matrix

jax.config.update("jax_enable_x64", True)


def bench(name, f_loss, grad_loss, x0, nm_maxiter):
    # gradient method
    n_g = [0]
    def obj_grad(xn):
        n_g[0] += 1
        x = jnp.array(xn)
        return float(f_loss(x)), np.array(grad_loss(x))
    t0 = time.perf_counter()
    r_g = minimize(obj_grad, np.array(x0), jac=True, method="L-BFGS-B",
                   options={"maxiter": 500, "gtol": 1e-10})
    t_g = time.perf_counter() - t0

    # derivative-free
    n_nm = [0]
    def obj_nm(xn):
        n_nm[0] += 1
        return float(f_loss(jnp.array(xn)))
    t0 = time.perf_counter()
    r_nm = minimize(obj_nm, np.array(x0), method="Nelder-Mead",
                    options={"maxiter": nm_maxiter, "xatol": 1e-6, "fatol": 1e-6})
    t_nm = time.perf_counter() - t0

    speedup = n_nm[0] / max(n_g[0], 1)
    print(f"{name:<28} 梯度 {n_g[0]:>5} 次正演 ({t_g:.2f}s) | 无梯度 {n_nm[0]:>6} 次 ({t_nm:.2f}s) | 加速 {speedup:.0f}x")
    print(f"   梯度法最优 {r_g.fun:.6f} | Nelder-Mead 最优 {r_nm.fun:.6f}")
    return speedup


# 1. 井位优化 (2 参数, influence_2d)
f_wp = lambda p: influence_2d(p)
g_wp = jit(grad(f_wp))
bench("well placement (2 参数)", f_wp, g_wp, [0.3, 0.3], 500)

# 2. 线源反演 (5 参数, line_source)
y_obs = jnp.array([0.4, 0.9, 1.4, 1.9, 2.4])
t = jnp.logspace(-1.5, 1.0, 20)
x_true = jnp.array([0.3, 0.8, 1.3, 1.8, 2.3])
p_true = line_source(x_true, y_obs, t)
f_inv = lambda x: 0.5 * jnp.sum((line_source(x, y_obs, t) - p_true) ** 2)
g_inv = jit(grad(f_inv))
bench("source inversion (5 参数)", f_inv, g_inv, [0.4, 0.9, 1.4, 1.9, 2.4], 3000)

# 3. 多井井位 (6 参数, influence_matrix)
f_mw = lambda p: -jnp.sum(jnp.linalg.inv(influence_matrix(p.reshape(-1, 2))))
g_mw = jit(grad(f_mw))
bench("multi-well placement (6 参数)", f_mw, g_mw, [0.3, 0.3, 0.7, 0.7, 0.5, 0.2], 3000)
