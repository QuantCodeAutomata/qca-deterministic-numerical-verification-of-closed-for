"""
Efficient frontier computations for generalized Markowitz portfolios.

Implements both the risky-only efficient frontier (Propositions 3-4) and
the risk-free extended frontier (Proposition 5).

Custom implementations — Context7 found no library equivalent for this
generalized risk measure with linear adjustment term.
"""
import numpy as np
from typing import Tuple, Optional

from src.scalar_invariants import RiskyInvariants, compute_risky_invariants


def risky_frontier_coefficients(inv: RiskyInvariants, k: float) -> Tuple[float, float, float]:
    """
    Compute quadratic frontier coefficients in R_P = A_coef * mu^2 + B_coef * mu + C_coef.

    From Proposition 4:
        R_P(mu) = (a/(2d)) * mu^2 + ((a*e - b*(1+f))/d) * mu
                  + (a*e^2 - 2*b*e*(1+f) + c_mu*(1+f)^2) / (2*d) - g/2 + k

    Parameters
    ----------
    inv : RiskyInvariants
    k   : float

    Returns
    -------
    (A_coef, B_coef, C_coef) : float coefficients of mu^2, mu, constant
    """
    a, b, c_mu, d, e, f, g = inv.a, inv.b, inv.c_mu, inv.d, inv.e, inv.f, inv.g
    A_coef = a / (2.0 * d)
    B_coef = (a * e - b * (1.0 + f)) / d
    C_coef = (a * e**2 - 2.0 * b * e * (1.0 + f) + c_mu * (1.0 + f)**2) / (2.0 * d) - g / 2.0 + k
    return A_coef, B_coef, C_coef


def risky_frontier_grid(
    mu_grid: np.ndarray,
    inv: RiskyInvariants,
    k: float,
) -> np.ndarray:
    """
    Evaluate risky-only frontier risk for each return in mu_grid.

    Parameters
    ----------
    mu_grid : np.ndarray, array of target returns
    inv     : RiskyInvariants
    k       : float

    Returns
    -------
    R_grid : np.ndarray, risk values (same shape as mu_grid)
    """
    A_coef, B_coef, C_coef = risky_frontier_coefficients(inv, k)
    return A_coef * mu_grid**2 + B_coef * mu_grid + C_coef


def risky_frontier_upper_branch(
    R_P: float,
    inv: RiskyInvariants,
    k: float,
) -> float:
    """
    Compute expected return on the upper (efficient) branch of the risky frontier.

    mu = mu_Rmin + sqrt(2*d/a * (R_P - R_P,min))

    Parameters
    ----------
    R_P : float, risk value
    inv : RiskyInvariants
    k   : float

    Returns
    -------
    float, expected return on upper branch
    """
    from src.propositions import proposition_1_min_return, proposition_1_min_risk_formula
    mu_min = proposition_1_min_return(inv)
    R_min = proposition_1_min_risk_formula(inv, k)
    a, d = inv.a, inv.d
    arg = (2.0 * d / a) * (R_P - R_min)
    if arg < 0:
        if abs(arg) < 1e-10:
            arg = 0.0
        else:
            raise ValueError(f"R_P={R_P:.6f} below minimum risk {R_min:.6f}")
    return mu_min + np.sqrt(arg)


def rf_frontier_grid(
    R_P_grid: np.ndarray,
    Q_inv: np.ndarray,
    mu: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    r_f: float,
    c_f: float,
    k: float,
    branch: str = "upper",
) -> np.ndarray:
    """
    Compute risk-free frontier expected returns for an array of risk values.

    mu_P = r_f ± sqrt((2*R_P + q - 2*tilde_k) * p) - s

    Parameters
    ----------
    R_P_grid : np.ndarray, array of risk values
    Q_inv    : np.ndarray (n,n)
    mu       : np.ndarray (n,)
    c        : np.ndarray (n,)
    ones     : np.ndarray (n,)
    r_f      : float
    c_f      : float
    k        : float
    branch   : str, 'upper' or 'lower'

    Returns
    -------
    mu_grid : np.ndarray, expected returns (NaN where infeasible)
    """
    tilde_mu = mu - r_f * ones
    tilde_c = c - c_f * ones
    tilde_k = k + c_f

    p = float(tilde_mu @ Q_inv @ tilde_mu)
    q = float(tilde_c @ Q_inv @ tilde_c)
    s = float(tilde_mu @ Q_inv @ tilde_c)

    sign = 1.0 if branch == "upper" else -1.0
    args = (2.0 * R_P_grid + q - 2.0 * tilde_k) * p
    # Floor tiny negatives to zero
    args = np.where(np.abs(args) < 1e-10, 0.0, args)
    mu_grid = np.where(
        args >= 0,
        r_f + sign * np.sqrt(np.maximum(args, 0.0)) - s,
        np.nan,
    )
    return mu_grid


def rf_frontier_lower_bound(
    Q_inv: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    c_f: float,
    k: float,
) -> float:
    """
    Compute the minimum attainable risk on the risk-free frontier.

    R_min,rf = tilde_k - 1/2 * q = k + c_f - 1/2 * tilde_c Q^{-1} tilde_c^T

    Parameters
    ----------
    Q_inv : np.ndarray (n,n)
    c     : np.ndarray (n,)
    ones  : np.ndarray (n,)
    c_f   : float
    k     : float

    Returns
    -------
    float
    """
    tilde_c = c - c_f * ones
    tilde_k = k + c_f
    q = float(tilde_c @ Q_inv @ tilde_c)
    return tilde_k - 0.5 * q
