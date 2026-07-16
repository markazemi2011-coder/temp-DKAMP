"""
Distributed Elastic Net Convex Hull Classifier.

Provides direct access to the distributed version of ElasticKOCC
using DistEnetConvexHull from the original codebase.
"""

from copy import deepcopy
import numpy as np
import networkx as nx
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array
from sklearn.metrics.pairwise import pairwise_kernels
from scipy.linalg import solve_triangular
from tqdm import tqdm
import logging
import os

from ..network.graph import MyGraph
from .dkamp_solver import DKAMPAnomalySolver


def ensure_fitted(func):
    """Decorator to ensure the model is fitted before method execution."""
    def wrapper(self, *args, **kwargs):
        if not hasattr(self, "is_fitted_"):
            raise ValueError(
                f"This {self.__class__.__name__} instance is not fitted yet. "
                "Call it before using this method."
            )
        return func(self, *args, **kwargs)
    return wrapper


class DistEnetConvexHull(BaseEstimator, ClassifierMixin):
    """
    Distributed One-Class Classifier using Elastic Net and Convex Hull.
    
    This implementation uses the DKAMP solver for ensemble learning across
    a distributed graph topology.
    
    Parameters
    ----------
    landa1 : float, default=0.5
        Weight for L1 regularization (elastic net mixing).
    
    alpha : float, default=0.5
        Damping factor for KAMP updates.
    
    tau : float, default=0.1
        Thresholding parameter for soft thresholding.
    
    node_max_iter : int or list, default=50
        Maximum iterations per node.
    
    num_triggers : int, default=100
        Number of random node triggers.
    
    graph : nx.DiGraph or None, default=None
        Graph topology for distributed computation.
    
    metric : str, default='rbf'
        Kernel metric.
    
    thr : float, default=1.0
        Decision threshold.
    
    random_state : int or None, default=None
        Random seed.
    
    verbose : bool, default=False
        Verbosity flag.
    
    Attributes
    ----------
    X_target : ndarray
        Target class training data.
    P : ndarray
        Optimization matrix.
    n, m : int
        Number of samples and features.
    """
    
    def __init__(self, landa1=0.5, alpha=0.5, tau=0.1,
                 node_max_iter=50, num_triggers=100, graph=None,
                 metric='rbf', thr=1.0, kernel_params=None,
                 random_state=None, verbose=False):
        self._estimator_type = "classifier"
        self.landa1 = landa1
        self.landa2 = 1 - landa1
        self.alpha = alpha
        self.tau = tau
        self.node_max_iter = node_max_iter
        self.num_triggers = num_triggers
        self.graph = deepcopy(graph) if graph else None
        self.metric = metric
        self.thr = thr
        self.kernel_params = deepcopy(kernel_params) if kernel_params else {}
        self.random_state = random_state
        self.verbose = verbose
        
        log_dir = 'logs'
        os.makedirs(log_dir, exist_ok=True)
        logging.basicConfig(
            filename=os.path.join(log_dir, 'dist_enet_convex_hull.log'),
            level=logging.DEBUG if verbose else logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
    
    def _validate_kernel_params(self, X=None):
        """Validate kernel parameters."""
        params = self.kernel_params.copy()
        if self.metric in {'poly', 'rbf', 'sigmoid'} and 'gamma' not in params:
            if X is not None:
                params['gamma'] = 1.0 / (X.shape[1] * X.var()) if X.var() > 0 else 1.0
        return params
    
    def _adjust_kernel(self, X, Y=None):
        """Compute centered kernel matrix."""
        params = self._validate_kernel_params(X)
        if Y is None:
            Y = X
        G = pairwise_kernels(X, Y, metric=self.metric, **params)
        G_sum = G.sum()
        row_sum = G.sum(axis=1, keepdims=True)
        col_sum = G.sum(axis=0, keepdims=True)
        return G - (row_sum + col_sum) / X.shape[0] + G_sum / (X.shape[0] ** 2)
    
    def _calculate_P(self, X):
        """Compute optimization matrix P."""
        BTB = self._adjust_kernel(X)
        return (self.landa2 * np.identity(X.shape[0])) + BTB
    
    def _calculate_q(self, G, Ky):
        """Calculate q vector."""
        n = G.shape[0]
        G_sum = G.sum()
        Ky_sum = Ky.sum()
        row_sum = G.sum(axis=1, keepdims=True)
        h = Ky - (Ky_sum + row_sum) / n + G_sum / (n ** 2)
        return self.landa1 * np.ones((n, 1)) - 2 * h
    
    def fit(self, X, y=None):
        """Fit the model."""
        X = check_array(X, ensure_2d=True, dtype=np.float64)
        if y is not None:
            X, y = check_X_y(X, y, accept_sparse=False, ensure_2d=True, dtype=np.float64)
            self.classes_ = np.unique(y)
            mask = (y == self.target) if hasattr(self, 'target') else np.ones(len(y), dtype=bool)
            self.X_target = X[mask, :]
        else:
            self.X_target = X
        
        self.G = pairwise_kernels(self.X_target, metric=self.metric, 
                                   **self._validate_kernel_params(self.X_target))
        self.n, self.m = self.X_target.shape
        self.P = self._calculate_P(self.X_target)
        self.is_fitted_ = True
        
        if self.graph is None:
            self.graph = self._create_default_graph(5)
        
        return self
    
    def _create_default_graph(self, num_nodes):
        """Create default DAG."""
        rng = np.random.RandomState(self.random_state)
        G = nx.DiGraph()
        G.add_nodes_from(range(num_nodes))
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if rng.random() < 0.9:
                    G.add_edge(i, j)
        return G
    
    @ensure_fitted
    def __calculate_z__(self, sample):
        """Calculate z-score for sample."""
        Ky = self._adjust_kernel(self.X_target, sample)
        h = Ky - (Ky.sum() + self.G.sum(axis=1, keepdims=True)) / self.X_target.shape[0]
        h += self.G.sum() / (self.X_target.shape[0] ** 2)
        q = self.landa1 * np.ones((self.n, 1)) - 2 * h
        
        # Convert to KAMP format
        try:
            L = np.linalg.cholesky(self.P)
            y = -0.5 * solve_triangular(L, q, lower=True)
            A = L.T
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(self.P)
            eigvals = np.clip(eigvals, 0, None)
            L = eigvecs @ np.diag(np.sqrt(eigvals))
            y = -0.5 * solve_triangular(L, q, lower=False, check_finite=False)
            A = L.T
        
        scale_A = max(np.linalg.norm(A, ord='fro'), 1e-10)
        scale_y = max(np.linalg.norm(y), 1e-10)
        A = A / scale_A
        y = y / scale_y
        
        num_nodes = max(1, len(self.graph.nodes) if self.graph else 1)
        if num_nodes == 1:
            A_list = [A]
            y_list = [y]
        else:
            A_list = np.array_split(A, num_nodes, axis=0)
            y_list = np.array_split(y, num_nodes, axis=0)
        
        dk = DKAMPAnomalySolver(
            alpha=self.alpha, tau=self.tau, node_max_iter=self.node_max_iter,
            num_triggers=self.num_triggers, graph=self.graph,
            A_list=A_list, y_list=y_list, random_state=self.random_state,
            verbose=self.verbose
        )
        dk.fit()
        x = dk.solve() * scale_A * scale_y
        x = np.maximum(x, 0)
        
        return self.landa1 * x.sum() + self.landa2 * np.linalg.norm(x)
    
    @ensure_fitted
    def predict(self, X):
        """Predict inlier/outlier labels."""
        scores = self.decision_function(X)
        return np.where(scores <= self.thr, 1, -1)
    
    @ensure_fitted
    def decision_function(self, X):
        """Compute anomaly scores."""
        X = check_array(X, ensure_2d=True, dtype=np.float64)
        scores = np.array([self.__calculate_z__(s.reshape(1, -1)) for s in X])
        return scores
    
    def get_params(self, deep=True):
        """Get parameters."""
        return {
            'landa1': self.landa1,
            'alpha': self.alpha,
            'tau': self.tau,
            'node_max_iter': self.node_max_iter,
            'num_triggers': self.num_triggers,
            'graph': self.graph,
            'metric': self.metric,
            'thr': self.thr,
            'kernel_params': self.kernel_params,
            'random_state': self.random_state,
            'verbose': self.verbose,
        }
    
    def set_params(self, **params):
        """Set parameters."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
        return self
