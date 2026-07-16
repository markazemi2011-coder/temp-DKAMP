"""
ElasticKOCC Anomaly Detection Package

A one-class classifier for anomaly detection using Elastic Net and Convex Hull
with dual solver support: Quadratic Programming (QP) and Distributed Kalman
Approximate Message Passing (DKAMP).

This package implements the methodology from the thesis:
"Anomaly Detection using Single-Class Elastic Smooth Convex Loss with Ensemble Learning"

Author: Yousof Ghalenoei (4011366233)
Supervisor: Dr. Sadoghi
"""

from .core import ElasticKOCC, ThresholdFinder
from .distributed import DKAMPAnomalySolver, DistEnetConvexHull
from .network import MyGraph, Node, create_strongly_connected_graph, create_dag
from .utils import calculate_metrics, plot_signal_comparison

__version__ = "1.0.0"
__all__ = [
    "ElasticKOCC",
    "ThresholdFinder", 
    "DKAMPAnomalySolver",
    "DistEnetConvexHull",
    "MyGraph",
    "Node",
    "create_strongly_connected_graph",
    "create_dag",
    "calculate_metrics",
    "plot_signal_comparison",
]
