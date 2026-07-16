import numpy as np
from scipy.linalg import solve_triangular
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted, check_array
from typing import Optional, Callable
from numpy.typing import NDArray
from tqdm import tqdm

class KAMP(BaseEstimator):
    """
    Kalman-based Approximate Message Passing (KAMP) for compressed sensing.
    
    Parameters
    ----------
    alpha : float
        Damping factor in [0, 1].
    tau : float
        Thresholding parameter.
    max_iter : int
        Maximum number of iterations.
    tol : float, default=1e-8
        Convergence tolerance.
    denoiser : callable, optional
        Denoising function.
    subdif_denoiser : callable, optional
        Derivative of denoising function.
    """
    def __init__(self, alpha: float, tau: float, max_iter: int,
                 tol: float = 1e-8,
                 denoiser: Optional[Callable[[NDArray, float], NDArray]] = None,
                 subdif_denoiser: Optional[Callable[[NDArray, float], NDArray]] = None,
                 verbose: bool = False):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if tol <= 0:
            raise ValueError("tol must be positive")
        
        self.alpha = alpha
        self.tau = tau
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.denoiser = denoiser or (lambda r, tau: np.sign(r) * np.maximum(np.abs(r) - tau, 0))
        self.subdif_denoiser = subdif_denoiser or (lambda r, tau: np.squeeze((np.abs(r) > tau).astype(float)))
    
    def fit(self, A: NDArray, y: NDArray):
        """Initialize the model with sensing matrix and observations."""
        self.A = check_array(A)
        self.AT = self.A.T
        self.y = check_array(y, ensure_2d=False).reshape(-1, 1)
        self.m, self.n = self.A.shape
        self.sigma2 = min(self.m, self.n) / max(self.m, self.n)
        
        self.x = np.zeros((self.n, 1))
        self.I_n = np.eye(self.n)
        self.z = self.y.copy()
        self._P = self.sigma2 * self.I_n
        self.Q = self.sigma2 * self.I_n
        self.R = self.sigma2 * np.eye(self.m)
        self.is_fitted_ = True
        return self
    
    def __update_prior_estimation(self, r: NDArray) -> NDArray:
        return self.denoiser(r, self.tau)
    
    def __update_jacobian(self, r: NDArray) -> NDArray:
        d = self.subdif_denoiser(r, self.tau).flatten()
        return np.diag(d) @ (self.I_n - self.AT @ self.A)
    
    def __update_prior_covariance(self, J: NDArray, P: NDArray, Q: NDArray) -> NDArray:
        P_ = J @ P @ J.T + Q
        return np.clip(P_, -1e6, 1e6)
    
    def __update_kalman_gain(self, P_: NDArray, R: NDArray) -> NDArray:
        P_AT = P_ @ self.AT
        matrix = self.A @ P_AT + R
        epsilon = 1e-6 * np.linalg.norm(matrix, ord=2)
        matrix_reg = matrix + epsilon * np.eye(matrix.shape[0])
        try:
            L = np.linalg.cholesky(matrix_reg)
            temp = solve_triangular(L, P_AT.T, lower=True)
            G_T = solve_triangular(L.T, temp, lower=False)
            return G_T.T
        except np.linalg.LinAlgError:
            return P_AT @ np.linalg.pinv(matrix_reg)
    
    def __update_prior_residual(self, x_: NDArray) -> NDArray:
        x_clipped = np.clip(x_, -1e10, 1e10)
        result = self.y - self.A @ x_clipped
        if np.any(np.isnan(result)) or np.any(np.isinf(result)):
            result = np.nan_to_num(result, nan=0.0, posinf=1e10, neginf=-1e10)
        return result
    
    def __update_estimation(self, x_: NDArray, G: NDArray, r_: NDArray) -> NDArray:
        return x_ + G @ r_
    
    def __update_covariance(self, G: NDArray, P_: NDArray) -> NDArray:
        P = (self.I_n - G @ self.A) @ P_
        return np.clip(P, -1e6, 1e6)
    
    def __update_process_noise_covariance(self, G: NDArray, r_: NDArray) -> NDArray:
        Gv_ = G @ r_
        Q = self.alpha * self.Q + (1 - self.alpha) * (Gv_) @ (Gv_.T)
        return np.clip(Q, -1e6, 1e6)
    
    def __update_r(self, x_prev: NDArray, z_prev: NDArray) -> NDArray:
        x_clipped = np.clip(x_prev, -1e10, 1e10)
        z_clipped = np.clip(z_prev, -1e10, 1e10)
        result = x_clipped + self.AT @ z_clipped
        if np.any(np.isnan(result)) or np.any(np.isinf(result)):
            result = np.nan_to_num(result, nan=0.0, posinf=1e10, neginf=-1e10)
        return result
    
    @property
    def P(self):
        return self._P
    
    @P.setter
    def P(self, value):
        self._P = value
    
    def solve(self) -> NDArray:
        """Solve the sparse signal recovery problem."""
        check_is_fitted(self, "is_fitted_")
        for _ in tqdm(range(self.max_iter), ascii=True, leave=False, colour='blue'):
            x_prev = np.copy(self.x)
            r = self.__update_r(x_prev, self.z)
            x_ = self.__update_prior_estimation(r)
            J = self.__update_jacobian(r)
            P_ = self.__update_prior_covariance(J, self._P, self.Q)
            G = self.__update_kalman_gain(P_, self.R)
            r_ = self.__update_prior_residual(x_)
            self.x = self.__update_estimation(x_, G, r_)
            self._P = self.__update_covariance(G, P_)
            self.Q = self.__update_process_noise_covariance(G, r_)
            self.z = self.y - self.A @ self.x
            
            if np.any(np.isnan(self.x)) or np.any(np.isinf(self.x)):
                if self.verbose:
                    print("Warning: NaN or inf values detected, stopping iteration")
                break
            
            diff_norm = np.linalg.norm(self.x - x_prev)
            prev_norm = np.linalg.norm(x_prev)
            if prev_norm > 0 and diff_norm / prev_norm < self.tol:
                break
        return self.x
