---
title: "diffsemi: differentiable semi-analytic forward models for reservoir and well-testing problems"
authors:
  - name: "Rongwang Yin"
    orcid: "0000-0000-0000-0000"
    affiliation: 1
  - name: "Shaowei Zhang"
    orcid: "0000-0000-0000-0000"
    affiliation: 2
affiliations:
  - name: "Basic Experiment and Training Center, Hefei University, Hefei 230601, China"
    index: 1
  - name: "School of Computer Engineering, AnHui WenDa University of Information Engineering, Hefei 231201, China"
    index: 2
date: "2026-12-09"
bibliography: paper.bib
---

# Summary

`diffsemi` is an open-source Python library that makes semi-analytic reservoir and well-testing forward models differentiable by automatic differentiation. It implements the standard semi-analytic building blocks, line-source (exponential-integral) solutions, modal (eigenfunction) series for linear flow, and Green-function influence matrices for rectangular reservoirs, in JAX [@bradbury2018jax]. Because these forward models are exact, fast, and now differentiable, gradients with respect to any parameter flow through the semi-analytic solutions with machine precision, which unlocks gradient-based inversion, optimization, and uncertainty quantification that is otherwise blocked. The library reduces the number of forward solves needed for a well-posed multi-parameter inversion by one to two orders of magnitude relative to derivative-free methods, and it scales favorably with the number of parameters.

## Code metadata

| Nr | Code metadata description | Please fill in this column |
|----|---------------------------|---------------------------|
| C1 | Current code version | v0.1.0 |
| C2 | Permanent link to code/repository used for this code version | https://doi.org/10.5281/zenodo.24990763 |
| C3 | Permanent link to Reproducible Capsule | — |
| C4 | Legal Code License | MIT |
| C5 | Code versioning system used | git |
| C6 | Software code languages, tools, and services used | Python, JAX |
| C7 | Compilation requirements, operating environments & dependencies | Python ≥ 3.9; JAX, NumPy, SciPy |
| C8 | If available Link to developer documentation/manual | https://github.com/rwyin08-bit/diffsemi |
| C9 | Support email for questions | rwyin08@gmail.com |

# Statement of need

Semi-analytic models, Green functions, Laplace-domain modal sums, and line-source solutions, are the workhorse of pressure-transient analysis and rate-transient analysis because a single forward evaluation costs microseconds rather than the minutes of a numerical reservoir simulator. This speed makes them the natural engine for any workflow that calls the forward model many times: history matching, uncertainty quantification by Monte Carlo or Markov-chain Monte Carlo, and well-placement optimization. Those workflows, however, are almost always driven by derivative-free optimizers or finite-difference gradients, because semi-analytic solutions have not exposed analytic gradients. Derivative-free methods suffer from the curse of dimensionality, and finite differences cost one additional forward solve per parameter and introduce truncation error.

Fully differentiable *numerical* reservoir simulators now exist [@moyner2025jutuldarcy], but they are heavy machinery: the differentiability comes at the cost of the finite-volume discretization and its runtime, not the microsecond semi-analytic forward model. `diffsemi` fills the gap between the two: it keeps the semi-analytic speed and differentiates through it, so the gradient is exact and costs no finite-difference solves. To our knowledge this is the first open-source library that makes the standard semi-analytic reservoir solutions themselves differentiable.

# Software description

`diffsemi` is a small JAX library structured around a few composable forward models. Each model is a pure function of the parameters to be inverted or optimized, written so that `jax.grad` and `jax.jit` apply directly.

- **Line-source model** (`forward.line_source`): the exponential-integral solution [@theis1935relation] for a set of point sources, used for interference and source-location inversion. The `Ei` function is differentiated through `jax.scipy.special.expi`.
- **Modal (eigenfunction) model** (`forward.modal_1d`): the one-dimensional constant-pressure linear-flow series [@wattenbarger1998production], the backbone of rate-transient analysis, differentiable in the diffusivity.
- **Influence-matrix model** (`forward.influence_2d`): the Green-function influence matrix for a rectangular reservoir with no-flow boundaries [@gringarten1974unsteady], used for productivity-index and well-placement optimization.

The differentiability is the point, not an afterthought. The forward models avoid branches and use only differentiable primitives, so the Jacobian is obtained by reverse-mode automatic differentiation without any hand-written derivative. The repository includes unit tests that check each analytic gradient against a central finite-difference gradient, and synthetic closed-loop tests that recover known parameters from simulated observations.

# Illustrative examples

Three examples demonstrate where the exact gradient changes what is feasible.

**Well-placement optimization.** Maximizing the productivity index of a well in a rectangular reservoir with no-flow boundaries is a two-parameter problem solved by the influence-matrix model. The L-BFGS optimizer driven by the analytic gradient converges in a handful of iterations to the physically expected well-centered location. For a low-dimensional problem like this the speedup over a derivative-free method is modest, because derivative-free methods only struggle in higher dimensions; the next example shows where the exact gradient is decisive.

**Scaling with the number of parameters.** On a well-posed $N$-parameter nonlinear regression (a full-rank cubic model evaluated with the same reverse-mode machinery as the forward models), L-BFGS with the analytic gradient requires 19, 40, and 55 forward evaluations at $N = 5, 10, 15$, while Nelder-Mead requires 631, 2061, and 6575; the speedup grows from 33$\times$ to 120$\times$. The gradient cost grows gently, while the derivative-free cost shows the superlinear growth of the curse of dimensionality.

**Uncertainty quantification.** Because one forward evaluation costs microseconds and is vectorized, Monte Carlo uncertainty propagation over thousands of samples completes in milliseconds on a GPU or in seconds on a CPU, making interactive uncertainty quantification practical.

# Impact

The library targets researchers and practitioners who already build on semi-analytic reservoir models and who currently reach for derivative-free optimizers or finite-difference gradients. The intended users are pressure-transient and rate-transient analysts performing history matching, uncertainty quantification, or well-location and completion optimization. The software is a dependency, not an application: it is designed to be imported into existing inversion and optimization workflows.

# Conclusions

`diffsemi` provides exact, automatic gradients through the standard semi-analytic reservoir forward models, closing the gap between the microsecond speed of semi-analytic solutions and the gradient-based workflows that this speed enables. It is small, tested, and dependency-light, and it is distributed under the MIT license.

# References

The reference list is generated from `paper.bib`.
