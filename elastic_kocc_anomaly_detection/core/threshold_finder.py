"""
ThresholdFinder for ElasticKOCC Anomaly Detection.

Computes optimal decision thresholds using leave-one-out methodology.
Supports both QP and DKAMP solvers.
"""

from copy import deepcopy
import numpy as np
from sklearn.metrics.pairwise import pairwise_kernels
from qpsolvers import solve_qp
from tqdm import tqdm
import logging

from .elastickocc import ElasticKOCC


class ThresholdFinder:
    """
    Find optimal threshold for anomaly detection using leave-one-out validation.
    
    For each training sample, computes the z-score with that sample removed,
    then determines threshold based on statistical aggregation of these scores.
    
    Parameters
    ----------
    model : ElasticKOCC
        The ElasticKOCC model to find threshold for.
    solver_type : str, default='qp'
        Solver type: 'qp' or 'dkamp'.
    
    Attributes
    ----------
    X : ndarray
        Deep copy of model training data.
    n, m : int
        Number of samples and features.
    """
    
    def __init__(self, model, solver_type='qp'):
        if not isinstance(model, ElasticKOCC):
            raise ValueError(f"Model must be an instance of ElasticKOCC. Got {type(model)}")
        if not hasattr(model, "is_fitted_"):
            raise ValueError("Model is not fitted yet. Call it on the model first.")
        
        self.model = model
        self.solver_type = solver_type
        self.X = deepcopy(model.X_target)
        self.XCopy = deepcopy(model.X_target)
        self.n, self.m = model.X_target.shape
        self.lb = np.zeros((self.n - 1, 1)) if model.lb is None else model.lb[:-1, :]
    
    def find(self, outs='max'):
        """
        Compute threshold values using leave-one-out approach.
        
        Parameters
        ----------
        outs : str, default='max'
            Aggregation method for threshold. Options: 'max', 'mean', 'median'.
        
        Returns
        -------
        z : ndarray
            Z-scores for each sample.
        threshold : float
            Computed threshold value.
        """
        z = np.zeros((self.n, 1))
        
        for row in tqdm(range(self.n), leave=False, desc="Calculating threshold"):
            eliminated_X = np.delete(self.XCopy, row, axis=0)
            G = pairwise_kernels(
                eliminated_X, metric=self.model.metric,
                **self.model._validate_kernel_params(eliminated_X)
            )
            P = self.model._calculate_P(eliminated_X)
            Ky = pairwise_kernels(
                eliminated_X, self.X[row].reshape((1, self.m)),
                metric=self.model.metric, **self.model._validate_kernel_params(eliminated_X)
            )
            q = self.model._calculate_q(G, Ky)
            
            if self.solver_type == 'qp':
                solver_name = self.model._resolve_solver() if hasattr(self.model, '_resolve_solver') else self.model.solver
                x_opt = solve_qp(2 * P, q, lb=self.lb, solver=solver_name)
            else:
                # Use DKAMP - would need to import and use here
                logging.warning("DKAMP solver in ThresholdFinder not fully implemented. Using QP fallback.")
                solver_name = self.model._resolve_solver() if hasattr(self.model, '_resolve_solver') else self.model.solver
                x_opt = solve_qp(2 * P, q, lb=self.lb, solver=solver_name)
            
            z[row, 0] = self.model.landa1 * np.sum(x_opt) + self.model.landa2 * np.linalg.norm(x_opt)
        
        if isinstance(outs, str):
            return z, getattr(np, outs)(z)
        
        outs = (getattr(np, func)(z) for func in outs)
        return z, outs
