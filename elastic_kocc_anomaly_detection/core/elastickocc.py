"""
ElasticKOCC: One-Class Classifier with Dual Solver Support

This module implements the ElasticKOCC classifier which solves the optimization:
    
    min_x: lambda1 * sum(x) + lambda2 * ||x||_2
    s.t.: 2Px = q
          x >= 0

where:
- lambda1 + lambda2 = 1 (elastic net mixing parameter)
- P = lambda2 * I + B^T * B (B is the centered kernel matrix)
- q = lambda1 * 1 - 2h
- h = Ky - (sum(Ky) + row_sum(G))/n + sum(G)/n^2

For DKAMP solver, the QP problem is transformed to y = A @ x format
via Cholesky decomposition: P = L @ L^T, y = -0.5 * L^T^{-1} @ q
"""

from copy import deepcopy
import logging
import os
import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array
from sklearn.metrics import pairwise_kernels
from tqdm import tqdm
import qpsolvers as qps
from qpsolvers import solve_qp

# Import for DKAMP solver
from ..network.graph import MyGraph
from ..distributed.dkamp_solver import DKAMPAnomalySolver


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


class ElasticKOCC(BaseEstimator, ClassifierMixin):
    """
    One-Class Classifier for Anomaly Detection using Elastic Net and Convex Hull.
    
    Supports dual solver types:
    - 'qp': Quadratic Programming solver (default, uses qpsolvers)
    - 'dkamp': Distributed Kalman Approximate Message Passing solver
    
    Parameters
    ----------
    landa1 : float, default=0.5
        Weight for L1 regularization. Must be in [0, 1].
        lambda1 + lambda2 = 1 where lambda2 = 1 - landa1 controls L2 regularization.
    
    solver_type : str, default='qp'
        Solver type: 'qp' for Quadratic Programming, 'dkamp' for Distributed KAMP.
    
    target : int, default=1
        Target class label for one-class classification.
    
    lb : ndarray of shape (n_samples,) or None, default=None
        Lower bounds for QP optimization variables. Defaults to zeros.
    
    solver : str, default='osqp'
        QP solver to use (only for qp solver_type). Options include 'osqp', 'quadprog', etc.
    
    metric : str or callable, default=None
        Kernel metric for pairwise similarity. Options: 'rbf', 'poly', 'sigmoid', etc.
    
    onlyTarget : bool, default=True
        Whether to use only target class samples for training.
    
    thr : float, default=1.0
        Decision threshold for classification.
    
    alpha : float, default=0.5
        Damping factor for DKAMP solver (only used when solver_type='dkamp').
        Must be in [0, 1].
    
    tau : float, default=0.1
        Thresholding parameter for DKAMP solver (only used when solver_type='dkamp').
    
    node_max_iter : int or list, default=50
        Maximum iterations per node for DKAMP solver.
    
    num_triggers : int, default=100
        Number of random node triggers for DKAMP solver.
    
    graph : nx.DiGraph or MyGraph or None, default=None
        Graph topology for distributed computation (used when solver_type='dkamp').
    
    random_state : int or None, default=None
        Random seed for reproducibility.
    
    just_dag : bool, default=False
        If True, enforce DAG topology for distributed solver.
    
    verbose : bool, default=False
        Verbosity flag for distributed solver output.
    
    Attributes
    ----------
    X_target : ndarray
        Target class training data.
    G : ndarray
        Pairwise kernel matrix of training data.
    P : ndarray
        Optimization matrix P = lambda2*I + B^T*B.
    n, m : int
        Number of training samples and features.
    is_fitted_ : bool
        Whether the model has been fitted.
    
    Examples
    --------
    >>> from elastic_kocc_anomaly_detection import ElasticKOCC
    >>> import numpy as np
    >>> 
    >>> # Using QP solver
    >>> model_qp = ElasticKOCC(solver_type='qp', landa1=0.5, metric='rbf')
    >>> model_qp.fit(X_train, y_train)
    >>> predictions = model_qp.predict(X_test)
    >>> 
    >>> # Using DKAMP solver
    >>> import networkx as nx
    >>> graph = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 4)])
    >>> model_dkamp = ElasticKOCC(
    ...     solver_type='dkamp', landa1=0.5, metric='rbf',
    ...     alpha=0.7, tau=0.5, graph=graph
    ... )
    >>> model_dkamp.fit(X_train, y_train)
    >>> predictions = model_dkamp.predict(X_test)
    
    Notes
    -----
    The model computes the centered kernel matrix B via:
        B = K - (row_sum(K) + col_sum(K))/n + sum(K)/n^2
    
    where K is the pairwise kernel matrix. This centering ensures the kernel
    is centered around the origin in the feature space.
    """
    
    def __init__(self, landa1=0.5, solver_type='qp', target=1, lb=None,
                 solver='osqp', metric=None, onlyTarget=True, thr=1.0,
                 alpha=0.5, tau=0.1, node_max_iter=50, num_triggers=100,
                 graph=None, random_state=None, just_dag=False, verbose=False,
                 kernel_params=None, degree=3, gamma='scale', coef0=1.0):
        if not (landa1 >= 0 and landa1 <= 1):
            raise ValueError(f"landa1 ({landa1}) must be in [0, 1] interval!")
        if solver_type not in ('qp', 'dkamp'):
            raise ValueError(f"solver_type must be 'qp' or 'dkamp', got '{solver_type}'")
        if solver_type == 'dkamp' and alpha is not None and not (0 <= alpha <= 1):
            raise ValueError("alpha must be in [0, 1] for DKAMP solver")
        
        # Elastic net parameters
        self.landa1 = landa1
        self.landa2 = 1 - landa1
        self.target = target
        self.lb = lb
        self.solver = solver
        self.solver_type = solver_type
        
        # Kernel parameters
        self.metric = metric
        self.onlyTarget = onlyTarget
        self.thr = thr
        self.kernel_params = kernel_params if kernel_params else {}
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        
        # DKAMP solver parameters
        self.alpha = alpha
        self.tau = tau
        self.node_max_iter = node_max_iter
        self.num_triggers = num_triggers
        self.graph = graph
        self.random_state = random_state
        self.just_dag = just_dag
        self.verbose = verbose
        
        self.return_label = False
        
        # Setup logging
        log_dir = 'logs'
        os.makedirs(log_dir, exist_ok=True)
        logging.basicConfig(
            filename=os.path.join(log_dir, 'elastic_kocc.log'),
            level=logging.DEBUG if verbose else logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
    
    def _validate_kernel_params(self, X=None):
        """Validate and adjust kernel-specific parameters."""
        kernel_params = self.kernel_params.copy()
        if self.metric in {'poly', 'rbf', 'sigmoid'} and 'gamma' not in kernel_params:
            if self.gamma == 'scale' and X is not None:
                kernel_params['gamma'] = 1.0 / (X.shape[1] * X.var()) if X.var() > 0 else 1.0
            elif self.gamma == 'auto':
                kernel_params['gamma'] = 1.0 / X.shape[1] if X is not None else 1.0
            else:
                kernel_params['gamma'] = self.gamma
        if self.metric == 'poly':
            kernel_params['degree'] = kernel_params.get('degree', self.degree)
            kernel_params['coef0'] = kernel_params.get('coef0', self.coef0)
        if self.metric == 'sigmoid':
            kernel_params['coef0'] = kernel_params.get('coef0', self.coef0)
        return kernel_params

    def _resolve_solver(self):
        """Resolve a supported qpsolvers backend for the current environment."""
        if self.solver in qps.available_solvers:
            return self.solver

        fallback_order = ['osqp', 'quadprog']
        for fallback_solver in fallback_order:
            if fallback_solver in qps.available_solvers:
                if self.solver is not None and self.solver != fallback_solver:
                    logging.warning(
                        f"QP solver '{self.solver}' is unavailable; falling back to '{fallback_solver}'. "
                        f"Available solvers: {qps.available_solvers}"
                    )
                return fallback_solver

        if qps.available_solvers:
            return qps.available_solvers[0]

        raise RuntimeError(
            "No supported qpsolvers backend is installed. "
            "Install qpsolvers[open_source_solvers] or a compatible solver package."
        )

    def _adjust_kernel(self, X, Y=None):
        """
        Compute centered pairwise kernel similarity matrix.
        
        The centering transformation in kernel space:
            B = K - (row_sum(K) + col_sum(K))/n + sum(K)/n^2
        
        This ensures the kernel matrix is centered, equivalent to
        subtracting the mean in feature space before computing inner products.
        
        Parameters
        ----------
        X : ndarray of shape (n_samples_X, n_features)
            First set of samples.
        Y : ndarray of shape (n_samples_Y, n_features) or None
            Second set of samples. If None, Y = X.
        
        Returns
        -------
        B : ndarray of shape (n_samples_X, n_samples_Y)
            Centered kernel similarity matrix.
        """
        kernel_params = self._validate_kernel_params(X)
        if Y is None:
            Y = X
        G = pairwise_kernels(X, Y, metric=self.metric, **kernel_params)
        G_sum = G.sum()
        row_sum = G.sum(axis=1, keepdims=True)
        col_sum = G.sum(axis=0, keepdims=True)
        return G - (row_sum + col_sum) / X.shape[0] + G_sum / (X.shape[0] ** 2)
    
    def _calculate_P(self, X):
        """
        Compute optimization matrix P = lambda2*I + B^T*B.
        
        The matrix P is the sum of:
        - lambda2 * Identity: L2 regularization term
        - B^T*B: Kernel-based similarity term (positive semi-definite)
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training samples.
        
        Returns
        -------
        P : ndarray of shape (n_samples, n_samples)
            Optimization matrix for QP.
        """
        BTB = self._adjust_kernel(X)
        return (self.landa2 * np.identity(X.shape[0])) + BTB
    
    def _calculate_q(self, G, Ky):
        """
        Calculate vector q for the quadratic optimization problem.
        
        q = lambda1 * 1 - 2h
        where h = Ky - (sum(Ky) + row_sum(G))/n + sum(G)/n^2
        
        Parameters
        ----------
        G : ndarray
            Centered kernel matrix of training data.
        Ky : ndarray
            Kernel similarity between training data and query sample.
        
        Returns
        -------
        q : ndarray
            Vector for QP optimization.
        """
        n = G.shape[0]
        G_sum = G.sum()
        Ky_sum = Ky.sum()
        row_sum = G.sum(axis=1, keepdims=True)
        h = Ky - (Ky_sum + row_sum) / n + G_sum / (n ** 2)
        return self.landa1 * np.ones((n, 1)) - 2 * h
    
    def _convert_qp_to_kamp(self, P, q):
        """
        Convert QP problem to KAMP format (y = A @ x).
        
        The transformation uses Cholesky decomposition:
            P = L @ L^T
            y = -0.5 * L^{-1} @ q
            A = L^T
        
        This transforms min(1/2*x^T*Px + q^T*x) to min(||y - Ax||_2).
        
        Parameters
        ----------
        P : ndarray of shape (n, n)
            Quadratic coefficient matrix.
        q : ndarray of shape (n, 1)
            Linear coefficient vector.
        
        Returns
        -------
        A_list : list of ndarray
            Partitioned measurement matrices for each node.
        y_list : list of ndarray
            Partitioned observation vectors for each node.
        scale : float
            Scaling factor for numerical stability.
        """
        from scipy.linalg import solve_triangular
        
        try:
            L = np.linalg.cholesky(P)
            y = -0.5 * solve_triangular(L, q, lower=True)
            A = L.T
        except np.linalg.LinAlgError:
            logging.warning("Cholesky decomposition failed. Using fallback method.")
            eigvals, eigvecs = np.linalg.eigh(P)
            eigvals = np.clip(eigvals, 0, None)
            L = eigvecs @ np.diag(np.sqrt(eigvals))
            y = -0.5 * solve_triangular(L, q, lower=False, check_finite=False)
            A = L.T
        
        A_norm = np.linalg.norm(A, ord='fro')
        y_norm = np.linalg.norm(y)
        scale_A = max(A_norm, 1e-10)
        scale_y = max(y_norm, 1e-10)
        A = A / scale_A
        y = y / scale_y
        
        # Determine number of nodes
        num_nodes = 5 if self.graph is None else len(self.graph.nodes)
        if num_nodes == 1:
            A_list = [A]
            y_list = [y]
        else:
            A_list = np.array_split(A, num_nodes, axis=0)
            y_list = np.array_split(y, num_nodes, axis=0)
        
        return A_list, y_list, scale_A * scale_y
    
    def fit(self, X, y=None):
        """
        Fit the ElasticKOCC model to training data.
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data.
        y : ndarray of shape (n_samples,), optional
            Class labels. If provided, only samples with target label are used.
        
        Returns
        -------
        self : ElasticKOCC
            Fitted estimator.
        """
        X = check_array(X, ensure_2d=True, dtype=np.float64)
        
        if y is not None:
            X, y = check_X_y(X, y, accept_sparse=False, ensure_2d=True, dtype=np.float64)
            self.return_label = True
            self.classes_ = np.unique(y)
            mask = (y == self.target)
            self.X_target = X[mask, :] if self.onlyTarget else X
        else:
            self.X_target = X
        
        # FIX (P0.1): Compute RAW kernel and store centering statistics
        # for consistent use in both _calculate_P and __calculate_z__
        # Ref: Schölkopf & Smola (2002) Learning with Kernels, Section 2.3
        # https://mitpress.mit.edu/9780262194755/learning-with-kernels/
        kernel_params = self._validate_kernel_params(self.X_target)
        self.G_raw = pairwise_kernels(
            self.X_target, metric=self.metric, **kernel_params
        )
        
        # Store raw kernel centering statistics for later reuse in __calculate_z__
        self._G_sum_raw = self.G_raw.sum()
        self._G_row_sum = self.G_raw.sum(axis=1, keepdims=True)
        self._G_col_sum = self.G_raw.sum(axis=0, keepdims=True)
        
        # Apply centering to G for internal use (as before)
        self.n = self.X_target.shape[0]
        self.G = (self.G_raw - 
                  (self._G_row_sum + self._G_col_sum) / self.n + 
                  self._G_sum_raw / (self.n ** 2))
        
        self.n, self.m = self.X_target.shape
        self.P = self._calculate_P(self.X_target)
        self.lb = np.zeros((self.n, 1)) if self.lb is None else self.lb
        
        self.is_fitted_ = True
        return self
    
    @ensure_fitted
    def __calculate_z__(self, sample):
        """
        Calculate the z-value (anomaly score) for a single sample.
        
        The z-value represents the distance from the learned convex hull:
            z = lambda1 * sum(alpha) + lambda2 * ||alpha||_2
        
        where alpha is the solution to the quadratic optimization problem.
        
        Parameters
        ----------
        sample : ndarray of shape (1, n_features)
            Query sample.
        
        Returns
        -------
        z_value : float
            Anomaly score. Lower values indicate closeness to inlier region.
        """
        # FIX (P0.1): Use stored training kernel centering statistics
        # for consistency with fit() method. Prevents train/test mismatch.
        # Ref: Schölkopf & Smola (2002) Learning with Kernels, Section 2.3
        kernel_params = self._validate_kernel_params(self.X_target)
        Ky_raw = pairwise_kernels(self.X_target, sample, metric=self.metric, **kernel_params)
        
        # Center using STORED training statistics (not recomputed per sample)
        Ky_sum = Ky_raw.sum()
        h = (Ky_raw - 
             (Ky_sum + self._G_row_sum) / self.n + 
             self._G_sum_raw / (self.n ** 2))
        
        q = self.landa1 * np.ones((self.n, 1)) - 2 * h
        
        if self.solver_type == 'qp':
            # Use QP solver
            solver_name = self._resolve_solver()
            x = solve_qp(2 * self.P, q, lb=self.lb, solver=solver_name)
        else:
            # Use DKAMP solver
            A_list, y_list, scale = self._convert_qp_to_kamp(self.P, q)
            dk = DKAMPAnomalySolver(
                alpha=self.alpha,
                tau=self.tau,
                node_max_iter=self.node_max_iter,
                num_triggers=self.num_triggers,
                graph=self.graph,
                A_list=A_list,
                y_list=y_list,
                random_state=self.random_state,
                just_dag=self.just_dag,
                verbose=self.verbose
            )
            dk.fit()
            x = dk.solve() * scale
            x = np.maximum(x, 0)  # Enforce non-negativity constraint
        
        z_value = self.landa1 * np.sum(x) + self.landa2 * np.linalg.norm(x)
        return z_value
    
    @ensure_fitted
    def predict(self, X):
        """
        Predict whether samples are inliers or outliers.
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Test data.
        
        Returns
        -------
        predictions : ndarray of shape (n_samples,)
            Predictions: +1 for inliers, -1 for outliers.
        """
        X = check_array(X, ensure_2d=True, dtype=np.float64)
        scores = self.decision_function(X)
        predictions = np.where(scores <= self.thr, +1, -1)
        
        if self.return_label:
            return predictions
        return predictions
    
    @ensure_fitted
    def decision_function(self, X):
        """
        Compute anomaly scores for each sample.
        
        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Test data.
        
        Returns
        -------
        scores : ndarray of shape (n_samples,)
            Anomaly scores. Lower scores indicate closeness to inlier region.
        """
        X = check_array(X, ensure_2d=True, dtype=np.float64)
        scores = np.array([self.__calculate_z__(sample.reshape(1, -1)) for sample in X])
        return scores
    
    def get_params(self, deep=True):
        """Get parameters for this estimator."""
        return {
            'landa1': self.landa1,
            'solver_type': self.solver_type,
            'target': self.target,
            'lb': self.lb,
            'solver': self.solver,
            'metric': self.metric,
            'onlyTarget': self.onlyTarget,
            'thr': self.thr,
            'alpha': self.alpha,
            'tau': self.tau,
            'node_max_iter': self.node_max_iter,
            'num_triggers': self.num_triggers,
            'graph': self.graph,
            'random_state': self.random_state,
            'just_dag': self.just_dag,
            'verbose': self.verbose,
            'kernel_params': self.kernel_params,
            'degree': self.degree,
            'gamma': self.gamma,
            'coef0': self.coef0,
        }
    
    def set_params(self, **params):
        """Set parameters for this estimator."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Invalid parameter '{key}' for estimator '{self.__class__.__name__}'")
        return self
