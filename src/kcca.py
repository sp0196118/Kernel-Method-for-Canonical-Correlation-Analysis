"""
kcca.py
-------
Standalone implementation of Kernel Canonical Correlation Analysis (KCCA).

Based on:
  B. Schölkopf, A. Smola, K. Müller — Kernel PCA (MIT Press, 1998)
  IE506 Course Project, IIT Bombay (Jan-May 2023), Team: The Learners

Usage
-----
    from src.kcca import KernelCCA

    model = KernelCCA(kernel='gaussian', sigma=1.0, eta=1.0, n_components=2)
    model.fit(X_train, Y_train)
    U, V = model.transform(X_test, Y_test)
    print(model.canonical_correlations())
"""

import numpy as np
from scipy.linalg import eig


# ---------------------------------------------------------------------------
# Kernel functions
# ---------------------------------------------------------------------------

def gaussian_kernel(X, Y, sigma=1.0):
    """RBF / Gaussian kernel: k(x,y) = exp(-||x-y||² / 2σ²)"""
    K = np.zeros((X.shape[0], Y.shape[0]))
    for i, xi in enumerate(X):
        for j, yj in enumerate(Y):
            K[i, j] = np.exp(-np.linalg.norm(xi - yj) ** 2 / (2 * sigma ** 2))
    return K


def linear_kernel(X, Y):
    """Linear kernel: k(x,y) = xᵀy"""
    return X @ Y.T


def polynomial_kernel(X, Y, degree=3, coef0=1.0):
    """Polynomial kernel: k(x,y) = (xᵀy + c)^d"""
    return (X @ Y.T + coef0) ** degree


def sigmoid_kernel(X, Y, kappa=1.0, theta=0.0):
    """Sigmoid kernel: k(x,y) = tanh(κ·xᵀy + θ)"""
    return np.tanh(kappa * X @ Y.T + theta)


def laplacian_kernel(X, Y, sigma=1.0):
    """Laplacian kernel: k(x,y) = exp(-||x-y|| / σ)"""
    K = np.zeros((X.shape[0], Y.shape[0]))
    for i, xi in enumerate(X):
        for j, yj in enumerate(Y):
            K[i, j] = np.exp(-np.linalg.norm(xi - yj) / sigma)
    return K


KERNEL_FNS = {
    'gaussian': gaussian_kernel,
    'linear': linear_kernel,
    'polynomial': polynomial_kernel,
    'sigmoid': sigmoid_kernel,
    'laplacian': laplacian_kernel,
}


# ---------------------------------------------------------------------------
# Core KCCA helpers
# ---------------------------------------------------------------------------

def _centering_matrix(n):
    """J = I - (1/n)11ᵀ"""
    return np.eye(n) - np.ones((n, n)) / n


def _compute_MLN(Kx, Ky, eta1=1.0, eta2=1.0):
    """
    Compute the M, L, N matrices for the generalized eigenvalue problem.

    M = (1/n) Kx J Ky
    L = (1/n) Kx J Kx + η₁ Kx
    N = (1/n) Ky J Ky + η₂ Ky
    """
    n = Kx.shape[0]
    J = _centering_matrix(n)
    M = (Kx.T @ J @ Ky) / n
    L = (Kx.T @ J @ Kx) / n + eta1 * Kx
    N = (Ky.T @ J @ Ky) / n + eta2 * Ky
    return M, L, N


def _solve_generalized_eig(M, L, N, n_components):
    """
    Solve the block generalized eigenvalue problem:
        [0   M ] [β]       [N  0] [β]
        [Mᵀ  0] [α]  = λ  [0  L] [α]

    Returns alpha, beta (projection coefficients), eigenvalues.
    """
    sz = M.shape[0]
    A = np.block([[np.zeros((sz, sz)), M],
                  [M.T, np.zeros((sz, sz))]])
    B = np.block([[N, np.zeros((sz, sz))],
                  [np.zeros((sz, sz)), L]])

    eigenvalues, eigenvectors = eig(A, B)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    beta = eigenvectors[:sz, :n_components]
    alpha = eigenvectors[sz:, :n_components]
    return alpha, beta, eigenvalues[:n_components]


# ---------------------------------------------------------------------------
# KernelCCA class
# ---------------------------------------------------------------------------

class KernelCCA:
    """
    Kernel Canonical Correlation Analysis.

    Parameters
    ----------
    kernel : str
        One of 'gaussian', 'linear', 'polynomial', 'sigmoid', 'laplacian'.
    n_components : int
        Number of canonical variates to extract.
    eta : float
        Regularization parameter (η). Higher values → more regularization.
    sigma : float
        Bandwidth for Gaussian / Laplacian kernels.
    degree : int
        Degree for polynomial kernel.
    """

    def __init__(self, kernel='gaussian', n_components=2, eta=1.0, sigma=1.0, degree=3):
        if kernel not in KERNEL_FNS:
            raise ValueError(f"Unknown kernel '{kernel}'. Choose from: {list(KERNEL_FNS)}")
        self.kernel = kernel
        self.n_components = n_components
        self.eta = eta
        self.sigma = sigma
        self.degree = degree
        self._fitted = False

    def _get_kernel(self, X, Y):
        fn = KERNEL_FNS[self.kernel]
        if self.kernel in ('gaussian', 'laplacian'):
            return fn(X, Y, sigma=self.sigma)
        elif self.kernel == 'polynomial':
            return fn(X, Y, degree=self.degree)
        else:
            return fn(X, Y)

    def fit(self, X, Y):
        """
        Fit KCCA on training data X (n × pₓ) and Y (n × pᵧ).
        """
        self.X_train_ = X
        self.Y_train_ = Y

        Kx = self._get_kernel(X, X)
        Ky = self._get_kernel(Y, Y)

        M, L, N = _compute_MLN(Kx, Ky, eta1=self.eta, eta2=self.eta)
        self.alpha_, self.beta_, self.eigenvalues_ = _solve_generalized_eig(
            M, L, N, self.n_components
        )
        self.Kx_train_ = Kx
        self.Ky_train_ = Ky
        self._fitted = True
        return self

    def transform(self, X, Y):
        """
        Project X and Y onto the canonical variates.

        Returns U (n_test × n_components) and V (n_test × n_components).
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        Kx_test = self._get_kernel(self.X_train_, X)   # (n_train × n_test)
        Ky_test = self._get_kernel(self.Y_train_, Y)

        U = (self.alpha_.T @ Kx_test).T   # (n_test × n_components)
        V = (self.beta_.T  @ Ky_test).T
        return U, V

    def fit_transform(self, X, Y):
        """Fit and return canonical variates on training data."""
        self.fit(X, Y)
        U = (self.alpha_.T @ self.Kx_train_).T
        V = (self.beta_.T  @ self.Ky_train_).T
        return U, V

    def canonical_correlations(self):
        """Return the canonical correlations (real part of eigenvalues)."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        return np.real(self.eigenvalues_)
