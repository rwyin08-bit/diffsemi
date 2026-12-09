# diffsemi

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24990763.svg)](https://doi.org/10.5281/zenodo.24990763)

Differentiable semi-analytic forward models for reservoir and well-testing
problems, built on [JAX](https://github.com/google/jax).

`diffsemi` provides the standard semi-analytic building blocks of
pressure-transient and rate-transient analysis — the line-source
(exponential-integral) solution, the one-dimensional modal (eigenfunction)
series for linear flow, and the Green-function influence matrix of a
rectangular reservoir — as *differentiable* JAX functions. The exact gradient
with respect to any parameter is obtained by reverse-mode automatic
differentiation, which unlocks gradient-based inversion, optimisation, and
uncertainty quantification that derivative-free methods make prohibitively
expensive.

## Installation

```bash
pip install -e .
```

Requires Python ≥ 3.9 and `jax`, `numpy`, `scipy`.

## Quick start

```python
import jax
import jax.numpy as jnp
from diffsemi import line_source, modal_1d, influence_2d

# 1D modal series, differentiable in the diffusivity eta
t = jnp.logspace(-2, 2, 80)
p = modal_1d(t, eta=1.0)
dp_deta = jax.grad(lambda eta: jnp.sum(modal_1d(t, eta)))(1.0)

# Line-source solution, differentiable in the source positions
x = jnp.array([0.3, 0.8, 1.3, 1.8, 2.3])
y_obs = jnp.array([0.4, 0.9, 1.4, 1.9, 2.4])
p = line_source(x, y_obs, t)

# Green-function influence (drawdown) of a source in a rectangular reservoir
G = influence_2d(jnp.array([0.5, 0.5]))
```

## Forward models

| Function | Model | Differentiable in |
|----------|-------|-------------------|
| `line_source` | Exponential-integral (Ei) line-source solution | source positions |
| `modal_1d` | 1D constant-pressure linear-flow modal series | diffusivity |
| `influence_2d` | Rectangular-reservoir Green-function influence | source position |
| `influence_matrix` | Multi-well influence matrix | well positions |

## Tests

```bash
pip install pytest
pytest tests/
```

The tests check each analytic gradient against a central finite-difference
gradient, and check the physical sanity of the forward models (e.g. the
early-time linear-flow slope of the modal series).

## License

[MIT](LICENSE)
