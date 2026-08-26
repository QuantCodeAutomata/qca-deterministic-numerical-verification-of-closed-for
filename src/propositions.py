"""
Closed-form implementations of Propositions 1–9 from the generalized Markowitz paper.

All formulas are custom implementations — Context7 found no library equivalent
for the generalized quadratic risk measure R_P(w) = 1/2 w Q w^T + c w^T + k.

Each proposition returns the portfolio weight vector and key portfolio metrics.
"""
import numpy as np
from typing import Tuple, Optional

from src.scalar_invariants import RiskyInvariants, RFInvariants


def proposition_1_global_min_risk(
    Q_inv: np.ndarray,
    mu: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    inv: RiskyInvariants,
    k: float,
) -> Tuple[np.ndarray, float, float]:
    """
    Proposition 1: Global minimum-risk portfolio (risky assets only).

    w_min^T = ((1 + f) / a) * Q^{-1} 1^T - Q^{-1} c^T

    Budget constraint: 1 w_min^T = 1 (verified numerically).
    Closed-form minimum risk: R_P,min = ((1+f)^2 - a*g) / (2*a) + k

    Parameters
    ----------
    Q_inv : np.ndarray (n,n)
    mu    : np.ndarray (n,)
    c     : np.ndarray (n,)
    ones  : np.ndarray (n,)
    inv   : RiskyInvariants
    k     : float

    Returns
    -------
    (w_min, mu_P, R_P) : portfolio weights, expected return, risk
    """
    a, f = inv.a, inv.f
    w_min = ((1.0 + f) / a) * (Q_inv @ ones) - (Q_inv @ c)
    return w_min


def proposition_1_min_risk_formula(inv: RiskyInvariants, k: float) -> float:
    """
    Closed-form minimum risk value from Proposition 1.

    R_P,min = ((1+f)^2 - a*g) / (2*a) + k
    """
    a, f, g = inv.a, inv.f, inv.g
    return ((1.0 + f)**2 - a * g) / (2.0 * a) + k


def proposition_1_min_return(inv: RiskyInvariants) -> float:
    """
    Expected return at the global minimum-risk portfolio.

    mu_Rmin = -e + b*(1+f)/a
    """
    a, b, e, f = inv.a, inv.b, inv.e, inv.f
    return -e + b * (1.0 + f) / a


def proposition_2_max_sharpe(
    Q_inv: np.ndarray,
    mu: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    r_f: float,
    rf_inv: RFInvariants,
    k: float,
) -> Tuple[np.ndarray, float]:
    """
    Proposition 2: Maximum Sharpe ratio portfolio.

    Uses tilde_mu = mu - r_f * ones.
    Requires k > 1/2 * g (strict positivity for non-degenerate Sharpe).

    w_SR^T = Q^{-1}( alpha * tilde_mu^T + beta * ones^T - c^T )

    where:
        denom  = A*D - B*(C+1)
        alpha  = (A*(E-2k) - (C+1)^2) / denom
        beta   = (D*(C+1) - B*(E-2k)) / denom

    Maximum Sharpe (closed form):
        S_max = sgn(B*(1+C) - A*D) * sqrt(2*Omega / Delta)

    Parameters
    ----------
    Q_inv  : np.ndarray (n,n)
    mu     : np.ndarray (n,)
    c      : np.ndarray (n,)
    ones   : np.ndarray (n,)
    r_f    : float
    rf_inv : RFInvariants
    k      : float

    Returns
    -------
    (w_SR, S_max_formula) : weights and closed-form maximum Sharpe value
    """
    tilde_mu = mu - r_f * ones
    A, B, C, D, E = rf_inv.A, rf_inv.B, rf_inv.C, rf_inv.D, rf_inv.E
    Delta, Omega = rf_inv.Delta, rf_inv.Omega

    denom = A * D - B * (C + 1.0)
    if abs(denom) < 1e-12:
        raise ValueError("A*D - B*(C+1) = 0; maximum Sharpe portfolio ill-posed.")

    alpha = (A * (E - 2.0 * k) - (C + 1.0)**2) / denom
    beta = (D * (C + 1.0) - B * (E - 2.0 * k)) / denom

    w_SR = Q_inv @ (alpha * tilde_mu + beta * ones - c)

    # Closed-form maximum Sharpe ratio
    sign = np.sign(B * (1.0 + C) - A * D)
    sharpe_arg = 2.0 * Omega / Delta
    if sharpe_arg < 0 and abs(sharpe_arg) < 1e-10:
        sharpe_arg = 0.0
    S_max = sign * np.sqrt(max(sharpe_arg, 0.0))

    return w_SR, float(S_max)


def proposition_3_min_risk_given_return(
    Q_inv: np.ndarray,
    mu: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    mu_0: float,
    inv: RiskyInvariants,
) -> np.ndarray:
    """
    Proposition 3: Minimum-risk portfolio for a prescribed expected return mu_0.

    Closed-form solution via Lagrangian:
        w*(mu_0) = Q^{-1}( lambda1 * mu^T + lambda2 * ones^T - c^T )

    where:
        lambda1 = (a*(mu_0+e) - b*(1+f)) / d
        lambda2 = (c_mu*(1+f) - b*(mu_0+e)) / d

    Parameters
    ----------
    Q_inv : np.ndarray (n,n)
    mu    : np.ndarray (n,)
    c     : np.ndarray (n,)
    ones  : np.ndarray (n,)
    mu_0  : float, target expected return
    inv   : RiskyInvariants

    Returns
    -------
    w : np.ndarray (n,), optimal portfolio weights
    """
    a, b, c_mu_val, d, e, f = inv.a, inv.b, inv.c_mu, inv.d, inv.e, inv.f

    lambda1 = (a * (mu_0 + e) - b * (1.0 + f)) / d
    lambda2 = (c_mu_val * (1.0 + f) - b * (mu_0 + e)) / d

    w = Q_inv @ (lambda1 * mu + lambda2 * ones - c)
    return w


def proposition_4_risky_frontier_risk(
    mu_0: float,
    inv: RiskyInvariants,
    k: float,
) -> float:
    """
    Proposition 4: Closed-form risky-only efficient frontier risk.

    R_P(mu) = (a/(2d)) * mu^2 + ((a*e - b*(1+f))/d) * mu
              + (a*e^2 - 2*b*e*(1+f) + c_mu*(1+f)^2) / (2*d) - g/2 + k

    Parameters
    ----------
    mu_0 : float, target return
    inv  : RiskyInvariants
    k    : float

    Returns
    -------
    float, minimum risk at mu_0
    """
    a, b, c_mu, d, e, f, g = inv.a, inv.b, inv.c_mu, inv.d, inv.e, inv.f, inv.g
    R = (
        (a / (2.0 * d)) * mu_0**2
        + ((a * e - b * (1.0 + f)) / d) * mu_0
        + (a * e**2 - 2.0 * b * e * (1.0 + f) + c_mu * (1.0 + f)**2) / (2.0 * d)
        - g / 2.0
        + k
    )
    return float(R)


def proposition_5_rf_frontier_return(
    R_P: float,
    Q_inv: np.ndarray,
    mu: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    r_f: float,
    c_f: float,
    k: float,
    branch: str = "upper",
) -> float:
    """
    Proposition 5: Expected return on the frontier with a risk-free asset.

    mu_P = r_f ± sqrt((2*R_P + q - 2*tilde_k) * p) - s

    where:
        tilde_c = c - c_f * ones,  tilde_k = k + c_f
        p = tilde_mu Q^{-1} tilde_mu^T
        q = tilde_c Q^{-1} tilde_c^T
        s = tilde_mu Q^{-1} tilde_c^T

    Domain: R_P >= tilde_k - q/2

    Parameters
    ----------
    R_P    : float, target risk value
    Q_inv  : np.ndarray (n,n)
    mu     : np.ndarray (n,)
    c      : np.ndarray (n,)
    ones   : np.ndarray (n,)
    r_f    : float
    c_f    : float
    k      : float
    branch : str, 'upper' (efficient) or 'lower' (inefficient)

    Returns
    -------
    float, expected portfolio return
    """
    tilde_mu = mu - r_f * ones
    tilde_c = c - c_f * ones
    tilde_k = k + c_f

    p = float(tilde_mu @ Q_inv @ tilde_mu)
    q = float(tilde_c @ Q_inv @ tilde_c)
    s = float(tilde_mu @ Q_inv @ tilde_c)

    arg = (2.0 * R_P + q - 2.0 * tilde_k) * p
    if arg < 0:
        if abs(arg) < 1e-10:
            arg = 0.0
        else:
            raise ValueError(
                f"Square-root argument {arg:.6e} < 0 at R_P={R_P:.4f}; "
                f"outside frontier domain."
            )
    sign = 1.0 if branch == "upper" else -1.0
    return r_f + sign * np.sqrt(arg) - s


def proposition_5_rf_portfolio(
    tilde_mu_0: float,
    Q_inv: np.ndarray,
    mu: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    r_f: float,
    c_f: float,
) -> Tuple[np.ndarray, float]:
    """
    Proposition 5: Closed-form risky allocation for a given excess-return target.

    w^T = Q^{-1}( ((tilde_mu_0 + tilde_mu Q^{-1} tilde_c^T)
                   / (tilde_mu Q^{-1} tilde_mu^T)) * tilde_mu^T - tilde_c^T )

    w_f = 1 - 1 w^T

    Parameters
    ----------
    tilde_mu_0 : float, target excess return (mu_P - r_f)
    Q_inv  : np.ndarray (n,n)
    mu     : np.ndarray (n,)
    c      : np.ndarray (n,)
    ones   : np.ndarray (n,)
    r_f    : float
    c_f    : float

    Returns
    -------
    (w, w_f) : risky weights and risk-free weight
    """
    tilde_mu = mu - r_f * ones
    tilde_c = c - c_f * ones
    p = float(tilde_mu @ Q_inv @ tilde_mu)
    s = float(tilde_mu @ Q_inv @ tilde_c)

    coeff = (tilde_mu_0 + s) / p
    w = Q_inv @ (coeff * tilde_mu - tilde_c)
    w_f = 1.0 - float(ones @ w)
    return w, w_f


def proposition_6_tangency(
    Q_inv: np.ndarray,
    mu: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    r_f: float,
    c_f: float,
) -> np.ndarray:
    """
    Proposition 6: Tangency portfolio (risky-only, lies on both frontiers at w_f=0).

    w_T^T = Q^{-1}( ((1 + 1 Q^{-1} tilde_c^T) / (1 Q^{-1} tilde_mu^T))
                    * tilde_mu^T - tilde_c^T )

    Conditions:
        1 Q^{-1} tilde_mu^T != 0
        (1 + 1 Q^{-1} tilde_c^T) / (1 Q^{-1} tilde_mu^T) > 0

    Parameters
    ----------
    Q_inv : np.ndarray (n,n)
    mu    : np.ndarray (n,)
    c     : np.ndarray (n,)
    ones  : np.ndarray (n,)
    r_f   : float
    c_f   : float

    Returns
    -------
    w_T : np.ndarray (n,), tangency portfolio weights
    """
    tilde_mu = mu - r_f * ones
    tilde_c = c - c_f * ones

    denom = float(ones @ Q_inv @ tilde_mu)
    if abs(denom) < 1e-12:
        raise ValueError("1 Q^{-1} tilde_mu^T = 0; tangency portfolio ill-posed.")

    numer_coeff = float(1.0 + ones @ Q_inv @ tilde_c)
    scale = numer_coeff / denom

    if scale <= 0:
        import warnings
        warnings.warn(
            f"Tangency scale = {scale:.6f} <= 0; tangency on lower branch.",
            RuntimeWarning,
        )

    w_T = Q_inv @ (scale * tilde_mu - tilde_c)
    return w_T


def proposition_8_max_utility(
    Q_inv: np.ndarray,
    mu: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    inv: RiskyInvariants,
    k: float,
) -> Tuple[np.ndarray, float]:
    """
    Proposition 8: Maximum utility portfolio (risky assets only).

    w_U^T = Q^{-1}( ((1 + 1 Q^{-1} c^T - 1 Q^{-1} mu^T) / (1 Q^{-1} 1^T))
                    * ones^T + mu^T - c^T )
    U_max = 1/2 * (c_mu - 2*e + g - (b - f - 1)^2 / a) - k

    Parameters
    ----------
    Q_inv : np.ndarray (n,n)
    mu    : np.ndarray (n,)
    c     : np.ndarray (n,)
    ones  : np.ndarray (n,)
    inv   : RiskyInvariants
    k     : float

    Returns
    -------
    (w_U, U_max) : weights and closed-form maximum utility
    """
    a, b, c_mu, e, f, g = inv.a, inv.b, inv.c_mu, inv.e, inv.f, inv.g

    scale = (1.0 + f - b) / a
    w_U = Q_inv @ (scale * ones + mu - c)

    U_max = 0.5 * (c_mu - 2.0 * e + g - (b - f - 1.0)**2 / a) - k
    return w_U, float(U_max)


def proposition_9_max_utility_rf(
    Q_inv: np.ndarray,
    mu: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    r_f: float,
    c_f: float,
    k: float,
) -> Tuple[np.ndarray, float, float]:
    """
    Proposition 9: Maximum utility portfolio with risk-free asset.

    w_UF^T = Q^{-1}( tilde_mu - tilde_c )^T
    w_f    = 1 - 1 w_UF^T

    U_max = r_f - tilde_k + (p + q - 2*s) / 2
    where:
        tilde_k = k + c_f
        p = tilde_mu Q^{-1} tilde_mu^T
        q = tilde_c Q^{-1} tilde_c^T
        s = tilde_mu Q^{-1} tilde_c^T

    Parameters
    ----------
    Q_inv : np.ndarray (n,n)
    mu    : np.ndarray (n,)
    c     : np.ndarray (n,)
    ones  : np.ndarray (n,)
    r_f   : float
    c_f   : float
    k     : float

    Returns
    -------
    (w_UF, w_f, U_max) : risky weights, risk-free weight, maximum utility
    """
    tilde_mu = mu - r_f * ones
    tilde_c = c - c_f * ones
    tilde_k = k + c_f

    w_UF = Q_inv @ (tilde_mu - tilde_c)
    w_f = 1.0 - float(ones @ w_UF)

    p = float(tilde_mu @ Q_inv @ tilde_mu)
    q = float(tilde_c @ Q_inv @ tilde_c)
    s = float(tilde_mu @ Q_inv @ tilde_c)

    U_max = r_f - tilde_k + (p + q - 2.0 * s) / 2.0
    return w_UF, float(w_f), float(U_max)
