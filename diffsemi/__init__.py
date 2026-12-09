# -*- coding: utf-8 -*-
"""diffsemi: differentiable semi-analytic forward models for reservoir and well-testing.

The library provides exact, JAX-differentiable semi-analytic forward models
(line-source, modal-series, and Green-function influence solutions) for
gradient-based inversion, optimisation, and uncertainty quantification.
"""
from .forward import line_source, modal_1d, influence_2d, influence_matrix

__version__ = "0.1.0"
__all__ = ["line_source", "modal_1d", "influence_2d", "influence_matrix", "__version__"]
