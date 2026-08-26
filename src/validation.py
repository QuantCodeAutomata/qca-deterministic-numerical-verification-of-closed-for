"""
Numerical validation utilities for generalized Markowitz replication.

Validates budget constraints, return constraints, frontier membership,
and Lagrangian first-order conditions.
"""
import numpy as np
from typing import Optional

from src.risk_measures import risk_risky, return_risky, risk_rf, return_rf
from src.frontier import risky_frontier_grid, rf_frontier_grid


def check_budget(w: np.ndarray, tol: float = 1e-8, label: str = "") -> float:
    """
    Check that portfolio weights sum to 1.

    Parameters
    ----------
    w     : np.ndarray, portfolio weights
    tol   : float, tolerance for equality check
    label : str, label for error message

    Returns
    -------
    float, deviation from 1.0
    """
    residual = abs(float(np.sum(w)) - 1.0)
    if residual > tol:
        import warnings
        warnings.warn(f"[{label}] Budget residual {residual:.2e} > tol {tol:.2e}")
    return residual


def check_return_constraint(
    w: np.ndarray,
    mu: np.ndarray,
    mu_target: float,
    tol: float = 1e-8,
    label: str = "",
) -> float:
    """
    Check that mu w^T equals the target expected return.

    Returns
    -------
    float, deviation from target
    """
    mu_actual = float(mu @ w)
    residual = abs(mu_actual - mu_target)
    if residual > tol:
        import warnings
        warnings.warn(
            f"[{label}] Return residual {residual:.2e} > tol {tol:.2e}; "
            f"got {mu_actual:.6f}, expected {mu_target:.6f}"
        )
    return residual


def check_frontier_membership_risky(
    w: np.ndarray,
    mu: np.ndarray,
    Q: np.ndarray,
    Q_inv: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    k: float,
    inv,
    tol: float = 1e-8,
    label: str = "",
) -> dict:
    """
    Verify a portfolio (w, mu_P, R_P) lies on the risky-only frontier.

    Returns
    -------
    dict with keys: budget_residual, formula_residual, direct_risk, formula_risk, mu_P
    """
    from src.frontier import risky_frontier_grid
    mu_P = return_risky(w, mu)
    R_direct = risk_risky(w, Q, c, k)
    R_formula = float(risky_frontier_grid(np.array([mu_P]), inv, k)[0])

    budget_res = check_budget(w, tol=tol, label=label)
    formula_res = abs(R_direct - R_formula)

    return {
        "mu_P": mu_P,
        "direct_risk": R_direct,
        "formula_risk": R_formula,
        "budget_residual": budget_res,
        "formula_residual": formula_res,
    }


def check_frontier_membership_rf(
    w: np.ndarray,
    w_f: float,
    mu: np.ndarray,
    Q: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    r_f: float,
    c_f: float,
    k: float,
    Q_inv: np.ndarray,
    tol: float = 1e-8,
    label: str = "",
) -> dict:
    """
    Verify a portfolio (w, w_f) lies on the risk-free frontier.

    Returns
    -------
    dict with keys: mu_P, direct_risk, formula_return, direct_return, residual
    """
    from src.frontier import rf_frontier_grid
    from src.risk_measures import risk_rf, return_rf

    mu_P = return_rf(w, w_f, mu, r_f)
    R_P = risk_rf(w, w_f, Q, c, c_f, k)

    # Compute frontier return at direct risk
    mu_frontier = rf_frontier_grid(
        np.array([R_P]), Q_inv, mu, c, ones, r_f, c_f, k, branch="upper"
    )[0]

    residual = abs(mu_P - mu_frontier) if not np.isnan(mu_frontier) else float("inf")

    return {
        "mu_P": mu_P,
        "R_P": R_P,
        "formula_return": float(mu_frontier) if not np.isnan(mu_frontier) else None,
        "residual": residual,
    }


def validate_nonnegativity(k: float, g: float, label: str = "") -> bool:
    """
    Check that k >= 1/2 * g (generalized risk nonnegativity condition).

    Parameters
    ----------
    k     : float
    g     : float, c Q^{-1} c^T
    label : str

    Returns
    -------
    bool, True if condition satisfied
    """
    ok = k >= 0.5 * g - 1e-12
    if not ok:
        import warnings
        warnings.warn(f"[{label}] Nonnegativity violated: k={k:.6f}, g/2={g/2:.6f}")
    return ok


def compute_lagrangian_foc_risky(
    w: np.ndarray,
    mu: np.ndarray,
    Q: np.ndarray,
    c: np.ndarray,
    lam1: float,
    lam2: float,
) -> np.ndarray:
    """
    Compute residual of the Lagrangian first-order conditions for risky frontier.

    FOC: Q w + c - lam1 * mu - lam2 * ones = 0

    Returns
    -------
    np.ndarray (n,), residual vector
    """
    ones = np.ones(len(w))
    return Q @ w + c - lam1 * mu - lam2 * ones
