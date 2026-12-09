# -*- coding: utf-8 -*-
"""Differentiable semi-analytic forward models for reservoir and well-testing problems.

Every function is a pure JAX function of its parameters, so ``jax.grad`` and
``jax.jit`` apply directly. The models are the standard semi-analytic building
blocks of pressure-transient and rate-transient analysis: the line-source
(exponential-integral) solution, the one-dimensional modal (eigenfunction)
series for linear flow, and the Green-function influence matrix of a
rectangular reservoir.
"""
import jax.numpy as jnp
from jax.scipy.special import expi

__all__ = ["line_source", "modal_1d", "influence_2d", "influence_matrix"]


def line_source(x, y_obs, t):
    """Line-source (exponential-integral) pressure response.

    .. math:: p(y_j, t_k) = \\sum_i -\\tfrac12 \\mathrm{Ei}\\bigl(-(x_i - y_j)^2/(4 t_k)\\bigr).

    Parameters
    ----------
    x : (N,) array
        Source positions (the parameters to invert or optimise).
    y_obs : (M,) array
        Observation points.
    t : (T,) array
        Times, positive.

    Returns
    -------
    p : (M, T) array
        Dimensionless pressure at each observation point and time.
    """
    u = (x[:, None, None] - y_obs[None, :, None]) ** 2 / (4.0 * t[None, None, :])
    return jnp.sum(-0.5 * expi(-u), axis=0)


def modal_1d(t, eta, nterms=60):
    """One-dimensional constant-pressure linear-flow modal series (Wattenbarger type).

    .. math:: p_D(t; \\eta) = \\sum_{n=0}^{\\infty} \\frac{1 - e^{-\\lambda_n \\eta t}}{\\lambda_n},
        \\quad \\lambda_n = (2n+1)^2 \\pi^2 / 4.

    Parameters
    ----------
    t : (T,) array
        Dimensionless time.
    eta : scalar or (K,) array
        Diffusivity (the parameter of interest).
    nterms : int
        Number of modes in the series (default 60).

    Returns
    -------
    p : (T,) or (K, T) array
        Dimensionless pressure.
    """
    lam = jnp.array([(2 * n + 1) ** 2 * jnp.pi ** 2 / 4.0 for n in range(nterms)])
    eta = jnp.asarray(eta)
    if eta.ndim == 0:
        lt = lam[None, :] * eta * t[:, None]          # (T, nterms)
        return jnp.sum((1.0 - jnp.exp(-lt)) / lam[None, :], axis=1)
    lt = lam[None, :, None] * eta[:, None, None] * t[None, None, :]  # (K, nterms, T)
    return jnp.sum((1.0 - jnp.exp(-lt)) / lam[None, :, None], axis=1)


def influence_2d(pos, Lx=1.0, Ly=1.0, nx=25, ny=25, s=0.01):
    """Green-function influence (dimensionless drawdown) of a source in a rectangular reservoir.

    .. math:: G(x, y) = \\sum_{n,m} \\frac{(2/L_x)\\cos^2(\\alpha_n x)\\,(2/L_y)\\cos^2(\\beta_m y)}
        {\\alpha_n^2 + \\beta_m^2 + s}.

    A smaller ``G`` means a higher productivity index (the source is farther from
    the no-flow boundaries).

    Parameters
    ----------
    pos : (2,) array
        Source position ``(x, y)``.
    Lx, Ly : float
        Reservoir dimensions.
    nx, ny : int
        Number of modes in each direction.
    s : float
        Small regulariser that removes the constant-mode singularity.

    Returns
    -------
    G : scalar
        Dimensionless drawdown (= 1 / productivity index).
    """
    x, y = pos
    ax = jnp.arange(1, nx + 1) * jnp.pi / Lx
    by = jnp.arange(1, ny + 1) * jnp.pi / Ly
    fx = (2.0 / Lx) * jnp.cos(ax * x) ** 2
    fy = (2.0 / Ly) * jnp.cos(by * y) ** 2
    denom = ax[:, None] ** 2 + by[None, :] ** 2 + s
    return jnp.sum(fx[:, None] * fy[None, :] / denom)


def influence_matrix(positions, Lx=1.0, Ly=1.0, nx=18, ny=18, s=0.01):
    """Multi-well influence matrix for a rectangular reservoir.

    .. math:: A_{ij} = \\sum_{n,m} \\frac{(2/L_x)c_n(x_i)c_n(x_j)\\,(2/L_y)c_m(y_i)c_m(y_j)}
        {\\alpha_n^2 + \\beta_m^2 + s}, \\quad c_n(x) = \\cos(\\alpha_n x).

    The total productivity index of the well group is ``1^T A^{-1} 1``.

    Parameters
    ----------
    positions : (N, 2) array
        Well positions.
    Lx, Ly : float
        Reservoir dimensions.
    nx, ny : int
        Number of modes in each direction.
    s : float
        Regulariser.

    Returns
    -------
    A : (N, N) array
        Influence matrix.
    """
    x = positions[:, 0]
    y = positions[:, 1]
    ax = jnp.arange(1, nx + 1) * jnp.pi / Lx
    by = jnp.arange(1, ny + 1) * jnp.pi / Ly
    cxn = jnp.cos(ax[:, None] * x[None, :])
    cym = jnp.cos(by[:, None] * y[None, :])
    denom = ax[:, None] ** 2 + by[None, :] ** 2 + s
    w = (2.0 / Lx) * (2.0 / Ly) / denom
    return jnp.einsum("ni,nj,mi,mj,nm->ij", cxn, cxn, cym, cym, w)
