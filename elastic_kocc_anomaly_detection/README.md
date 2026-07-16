# ElasticKOCC Anomaly Detection

A Python package for **one-class anomaly detection** using Elastic Net and Convex Hull with dual solver support: **Quadratic Programming (QP)** and **Distributed Kalman Approximate Message Passing (DKAMP)**.

## Overview

This package implements the methodology from the master's thesis:
**"Anomaly Detection using Single-Class Elastic Smooth Convex Loss with Ensemble Learning"**
by Yousof Ghalenoei (4011366233) under supervision of Dr. Sadoghi.

## Mathematical Foundation

The ElasticKOCC model solves the quadratic optimization problem:

`
min_a: lambda1 * sum(a) + lambda2 * ||a||_2
s.t.: 2Pa = q
      a >= 0
`

Where:
- lambda1 + lambda2 = 1 (elastic net mixing parameter)
- P = lambda2 * I + B^T * B (B is the centered kernel matrix)
- q = lambda1 * 1 - 2h
- h = Ky - (sum(Ky) + row_sum(G))/n + sum(G)/n^2

The **centered kernel transformation**:
`
B = K - (row_sum(K) + col_sum(K))/n + sum(K)/n^2
`

This centering ensures the kernel matrix is centered, equivalent to subtracting the mean in feature space.

### DKAMP Transformation

For the distributed solver, the QP problem is transformed to y = A @ x format via Cholesky decomposition:
`
P = L @ L^T
y = -0.5 * L^{-1} @ q
A = L^T
`

This allows solving the quadratic program as a linear least-squares problem using distributed consensus.

## Installation

```bash
pip install -e elastic_kocc_anomaly_detection/
```
OR
```bash
pip install -e .
```

## Package Structure

```
elastic_kocc_anomaly_detection/
+-- __init__.py             # Package exports
+-- core/
    +-- elastickocc.py     # ElasticKOCC classifier with dual solvers
    +-- threshold_finder.py # Optimal threshold computation
    +-- kamp.py             # KAMP base algorithm
+-- distributed/
    +-- dkamp_solver.py      # DKAMP adapter for anomaly detection
    +-- distributed_enet.py  # Direct DistEnetConvexHull implementation
+-- network/
    +-- graph.py             # MyGraph, Node classes
    +-- topology_generators.py # Graph topologies (DAG, cycles, etc.)
    +-- random_digraphs.py
+-- utils/
    +-- metrics.py           # Evaluation metrics
    +-- visualization.py     # Plotting utilities
    +-- helpers.py
```

## Quick Start

### Using QP Solver (Default)

```python
from elastic_kocc_anomaly_detection import ElasticKOCC
import numpy as np

# Generate or load data
X_train = np.random.randn(100, 2)  # Training on inliers only
X_test = np.random.randn(50, 2)     # Test data (mixed inliers/outliers)

# Create and fit model with QP solver
model = ElasticKOCC(
    landa1=0.5,              # Elastic net mixing
    solver_type='qp',         # Use QP solver
    metric='rbf',             # RBF kernel
    kernel_params={'gamma': 0.5}
)
model.fit(X_train)

# Predict anomalies
predictions = model.predict(X_test)  # +1 for inliers, -1 for outliers
scores = model.decision_function(X_test)  # Anomaly scores
```

### Using DKAMP Solver

```python
from elastic_kocc_anomaly_detection import ElasticKOCC, create_dag
import networkx as nx

# Create graph topology
graph = create_dag(num_nodes=5, edge_prob=0.9, random_state=42)

# Create and fit model with DKAMP solver
model = ElasticKOCC(
    landa1=0.5,              # Elastic net mixing
    solver_type='dkamp',       # Use DKAMP solver
    metric='rbf',             # RBF kernel
    kernel_params={'gamma': 0.5},
    alpha=0.7,                # Damping factor for DKAMP
    tau=0.5,                  # Thresholding parameter
    node_max_iter=20,         # Iterations per node
    num_triggers=50,          # Number of graph triggers
    graph=graph,
    random_state=42
)
model.fit(X_train)

# Predict anomalies
predictions = model.predict(X_test)
```

### Using DistEnetConvexHull Directly

```python
from elastic_kocc_anomaly_detection import DistEnetConvexHull, create_strongly_connected_graph

# Create strongly connected graph for distributed consensus
graph = create_strongly_connected_graph(num_nodes=5, random_state=42)

model = DistEnetConvexHull(
    landa1=0.5,
    alpha=0.7,
    tau=0.5,
    node_max_iter=20,
    num_triggers=50,
    graph=graph,
    metric='rbf',
    kernel_params={'gamma': 0.5}
)
model.fit(X_train)
predictions = model.predict(X_test)
```

## API Reference

### ElasticKOCC Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| landa1 | float | 0.5 | Weight for L1 regularization (0 to 1) |
| solver_type | str | 'qp' | 'qp' or 'dkamp' |
| target | int | 1 | Target class label |
| lb | ndarray | None | Lower bounds for QP variables |
| solver | str | 'osqp' | QP solver name |
| metric | str | None | Kernel metric ('rbf', 'poly', etc.) |
| onlyTarget | bool | True | Use only target class for training |
| thr | float | 1.0 | Decision threshold |
| alpha | float | 0.5 | DKAMP damping factor |
| tau | float | 0.1 | DKAMP threshold parameter |
| node_max_iter | int/list | 50 | Max iterations per node |
| num_triggers | int | 100 | Number of node triggers |
| graph | DiGraph | None | Graph topology for DKAMP |
| random_state | int | None | Random seed |
| verbose | bool | False | Verbosity flag |

### Key Methods

- fit(X, y=None) - Fit the model to training data
- predict(X) - Predict inlier/outlier labels (+1/-1)
- decision_function(X) - Compute anomaly scores
- get_params() / set_params() - Scikit-learn compatible parameter access

## Graph Topologies

The package provides several graph generators in 
elastic_kocc_anomaly_detection/network/topology_generators.py:

```python
from elastic_kocc_anomaly_detection import create_dag, create_strongly_connected_graph

# Create different topologies
dag = create_dag(num_nodes=5)  # Directed Acyclic Graph
cycle_graph = create_directed_with_cycles(num_nodes=5)
tree = create_tree_with_leaf_connections(num_nodes=5)
```

## Dependencies

- numpy >= 1.21.0
- scikit-learn >= 1.0.0
- networkx >= 2.6.0
- tqdm >= 4.62.0
- matplotlib >= 3.5.0
- qpsolvers >= 1.0.0
- scipy >= 1.7.0

## License

MIT License

## Author

Yousof Ghalenoei (4011366233)
Supervised by Dr. Sadoghi

