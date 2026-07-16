"""
Distributed module for DKAMP-based anomaly detection.

This module provides distributed computing capabilities using Kalman-based
Approximate Message Passing for the ElasticKOCC framework.
"""

from .dkamp_solver import DKAMPAnomalySolver
from .distributed_enet import DistEnetConvexHull

__all__ = ["DKAMPAnomalySolver", "DistEnetConvexHull"]
