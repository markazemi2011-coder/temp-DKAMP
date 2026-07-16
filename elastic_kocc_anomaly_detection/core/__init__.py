"""
Core module for ElasticKOCC with QP solver support.

This module provides the main ElasticKOCC classifier with two solver options:
- QP solver (default): Uses quadratic programming optimization via qpsolvers
- DKAMP solver: Uses Distributed Kalman Approximate Message Passing for ensemble learning
"""

from .elastickocc import ElasticKOCC
from .threshold_finder import ThresholdFinder
from .kamp import KAMP

__all__ = ["ElasticKOCC", "ThresholdFinder", "KAMP"]
