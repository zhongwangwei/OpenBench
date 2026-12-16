# -*- coding: utf-8 -*-
"""
OpenBench Core Module

This module provides the core functionality for model evaluation including:
- Statistical metrics for model-observation comparison
- Performance scoring functions for standardized evaluation
- Advanced statistical analysis tools
- Evaluation engines for different data types

The core module is organized into submodules:
- metrics: Statistical metrics calculation
- scores: Performance scoring functions
- statistics: Statistical analysis functions
- evaluation: Evaluation engines and processing classes
- comparison: Multi-model comparison tools
"""

from importlib import import_module

from .metrics import metrics
from .scores import scores
from openbench import __version__

# The configuration wizard only needs metric and score names. Load the
# evaluation engines (including distributed workers) when first requested.
_ENGINES = {
    "Evaluation_grid": ".evaluation",
    "Evaluation_stn": ".evaluation",
    "CZ_groupby": ".climatezone_groupby",
    "ComparisonProcessing": ".comparison",
    "LC_groupby": ".landcover_groupby",
}


def __getattr__(name):
    if name not in _ENGINES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_ENGINES[name], __name__), name)
    globals()[name] = value
    return value


_HAS_EVALUATION = True
_HAS_COMPARISON = True

__all__ = [
    "metrics",
    "scores",
    "Evaluation_grid",
    "Evaluation_stn",
    "ComparisonProcessing",
    "LC_groupby",
    "CZ_groupby",
    "__version__",
]

__author__ = "Zhongwang Wei"
__email__ = "zhongwang007@gmail.com"

Metrics = metrics
Scores = scores
