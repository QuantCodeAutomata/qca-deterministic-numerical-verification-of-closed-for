"""
Synthetic base parameters for generalized Markowitz experiments.

No empirical data required. All parameters are fixed from the paper's
base synthetic 4-asset example.
"""
import numpy as np
from typing import Tuple


def get_base_params() -> dict:
    """
    Return the base synthetic parameters for the 4-asset example.

    Returns
    -------
    dict with keys:
        n      : int, number of risky assets
        mu     : np.ndarray shape (4,), expected return vector
        Q      : np.ndarray shape (4,4), symmetric positive definite risk matrix
        c      : np.ndarray shape (4,), linear adjustment vector
        r_f    : float, risk-free rate
        c_f    : float, risk-free linear adjustment
        k      : float, additive constant (1/2 * c Q^{-1} c^T + 1)
        ones   : np.ndarray shape (4,), vector of ones
    """
    n = 4
    mu = np.array([2.0, 5.0, 9.0, 14.0])
    Q = np.array([
        [6.0,  2.0, -1.0, 0.0],
        [2.0,  5.0,  1.0, 1.0],
        [-1.0, 1.0,  4.0, 1.0],
        [0.0,  1.0,  1.0, 3.0],
    ])
    c = np.array([3.0, -4.0, 2.0, -1.0])
    r_f = 1.0
    c_f = 0.0
    ones = np.ones(n)

    # Compute k = 1/2 * c Q^{-1} c^T + 1 (full precision)
    Q_inv = np.linalg.inv(Q)
    g = c @ Q_inv @ c  # g = c Q^{-1} c^T
    k = 0.5 * g + 1.0

    return {
        "n": n,
        "mu": mu,
        "Q": Q,
        "c": c,
        "r_f": r_f,
        "c_f": c_f,
        "k": k,
        "g": g,
        "ones": ones,
    }


def validate_Q_positive_definite(Q: np.ndarray) -> None:
    """
    Validate that Q is symmetric and positive definite via Cholesky decomposition.
    Uses numpy.linalg.cholesky — Context7 confirmed.

    Parameters
    ----------
    Q : np.ndarray
        Matrix to validate.

    Raises
    ------
    AssertionError if Q is not symmetric.
    np.linalg.LinAlgError if Q is not positive definite.
    """
    assert np.allclose(Q, Q.T, atol=1e-12), "Q must be symmetric"
    # Cholesky raises LinAlgError if not positive definite
    np.linalg.cholesky(Q)
