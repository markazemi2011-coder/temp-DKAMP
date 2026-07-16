"""
Sample Usage Script for ElasticKOCC Anomaly Detection

This script demonstrates the ElasticKOCC classifier with QP, DKAMP, and
DistEnetConvexHull solvers for anomaly detection on synthetic data.
"""

import sys
import os

# Add workspace root to sys.path for imports
workspace_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)

import numpy as np
import time
import warnings

warnings.filterwarnings("ignore")

from elastic_kocc_anomaly_detection import (
    ElasticKOCC,
    DistEnetConvexHull,
)
from elastic_kocc_anomaly_detection.network import (
    create_dag,
    create_strongly_connected_graph,
)


def generate_synthetic_anomaly_data(n_samples, n_features, random_state=None):
    rng = np.random.RandomState(random_state)
    n_inliers = int(n_samples * 0.7)
    n_outliers = n_samples - n_inliers

    angles = rng.uniform(0, 2 * np.pi, n_inliers)
    radius = rng.uniform(0.5, 1.5, n_inliers)

    if n_features == 2:
        X_inliers = np.column_stack([
            radius * np.cos(angles),
            radius * np.sin(angles),
        ])
    else:
        X_inliers = rng.randn(n_inliers, n_features) * 0.5
        norms = np.linalg.norm(X_inliers, axis=1, keepdims=True)
        X_inliers = X_inliers / (norms + 1e-10) * radius.reshape(-1, 1)

    X_outliers = rng.uniform(-3, 3, (n_outliers, n_features))
    X = np.vstack([X_inliers, X_outliers])
    y = np.hstack([np.ones(n_inliers), -np.ones(n_outliers)])

    indices = rng.permutation(n_samples)
    return X[indices], y[indices]


def demo_qp_solver():
    print("=" * 60)
    print("QP Solver Demo")
    print("=" * 60)

    X, y = generate_synthetic_anomaly_data(
        n_samples=100, n_features=2, random_state=42
    )
    n_train = 70
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    model = ElasticKOCC(
        landa1=0.5, solver_type="qp", metric="rbf", gamma="scale"
    )
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    y_pred = model.predict(X_test)

    print("Training time:", train_time)
    print("Accuracy:", np.mean(y_pred == y_test))
    return {"method": "QP", "train_time": train_time}


def demo_dkamp_solver():
    print("=" * 60)
    print("DKAMP Solver Demo")
    print("=" * 60)

    X, y = generate_synthetic_anomaly_data(
        n_samples=100, n_features=2, random_state=42
    )
    n_train = 70
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    rng = np.random.RandomState(42)
    graph = create_dag(num_nodes=3, edge_prob=0.8, rng=rng)

    model = ElasticKOCC(
        landa1=0.5,
        solver_type="dkamp",
        metric="rbf",
        alpha=0.7,
        tau=0.1,
        node_max_iter=20,
        num_triggers=20,
        graph=graph,
        random_state=42,
        verbose=False,
    )
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    y_pred = model.predict(X_test)

    print("Training time:", train_time)
    print("Accuracy:", np.mean(y_pred == y_test))
    return {"method": "DKAMP", "train_time": train_time}


def demo_dist_enet():
    print("=" * 60)
    print("DistEnetConvexHull Demo")
    print("=" * 60)

    X, y = generate_synthetic_anomaly_data(
        n_samples=100, n_features=2, random_state=42
    )
    n_train = 70
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    graph = create_strongly_connected_graph(
        num_nodes=3, self_loop_prob=0.3, random_state=42
    )

    model = DistEnetConvexHull(
        landa1=0.5,
        alpha=0.7,
        tau=0.1,
        metric="rbf",
        node_max_iter=20,
        num_triggers=20,
        graph=graph,
        random_state=42,
        verbose=False,
    )
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    y_pred = model.predict(X_test)

    print("Training time:", train_time)
    print("Accuracy:", np.mean(y_pred == y_test))
    return {"method": "DistEnetConvexHull", "train_time": train_time}


if __name__ == "__main__":
    print("ElasticKOCC Anomaly Detection - Sample Usage")
    print("=" * 60)

    results = []
    results.append(demo_qp_solver())
    results.append(demo_dkamp_solver())
    results.append(demo_dist_enet())

    print()
    print("=" * 60)
    print("Summary of Results")
    print("=" * 60)
    for result in results:
        print(result["method"], "Training:", result["train_time"])

    print()
    print("Sample usage completed successfully.")
