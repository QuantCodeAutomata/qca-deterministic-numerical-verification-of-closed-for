"""
Generalized quadratic risk measure and related portfolio evaluation functions.

The generalized risk measure is:
    R_P(w) = 1/2 w Q w^T + c w^T + k

Custom implementations — Context7 found no library equivalent for this
generalized risk measure (standard libraries use only 1/2 w Q w^T).
"""
import numpy as np


def risk_risky(
    w: np.ndarray,
    Q: np.ndarray,
    c: np.ndarray,
    k: float,
) -> float:
    """
    Evaluate generalized risk for a risky-only portfolio.

    R_P(w) = 1/2 w Q w^T + c w^T + k

    Parameters
    ----------
    w : np.ndarray (n,), portfolio weights (risky assets only)
    Q : np.ndarray (n,n), risk matrix
    c : np.ndarray (n,), linear adjustment vector
    k : float, additive constant

    Returns
    -------
    float, generalized risk value
    """
    return 0.5 * float(w @ Q @ w) + float(c @ w) + k


def risk_rf(
    w: np.ndarray,
    w_f: float,
    Q: np.ndarray,
    c: np.ndarray,
    c_f: float,
    k: float,
) -> float:
    """
    Evaluate generalized risk for a portfolio with a risk-free asset.

    R_P = 1/2 w Q w^T + c w^T + c_f * w_f + k
    Equivalently using tilde_c = c - c_f*ones and tilde_k = k + c_f:
        R_P = 1/2 w Q w^T + tilde_c w^T + tilde_k

    Parameters
    ----------
    w   : np.ndarray (n,), risky asset weights
    w_f : float, risk-free asset weight
    Q   : np.ndarray (n,n)
    c   : np.ndarray (n,)
    c_f : float
    k   : float

    Returns
    -------
    float
    """
    ones = np.ones(len(w))
    tilde_c = c - c_f * ones
    tilde_k = k + c_f
    return 0.5 * float(w @ Q @ w) + float(tilde_c @ w) + tilde_k


def return_risky(w: np.ndarray, mu: np.ndarray) -> float:
    """
    Compute expected return for a risky-only portfolio.

    Parameters
    ----------
    w   : np.ndarray (n,), portfolio weights
    mu  : np.ndarray (n,), expected return vector

    Returns
    -------
    float
    """
    return float(mu @ w)


def return_rf(w: np.ndarray, w_f: float, mu: np.ndarray, r_f: float) -> float:
    """
    Compute expected return for a portfolio with a risk-free asset.

    Parameters
    ----------
    w   : np.ndarray (n,), risky asset weights
    w_f : float, risk-free weight
    mu  : np.ndarray (n,)
    r_f : float

    Returns
    -------
    float
    """
    return float(mu @ w) + w_f * r_f


def sharpe_generalized(
    w: np.ndarray,
    mu: np.ndarray,
    Q: np.ndarray,
    c: np.ndarray,
    k: float,
    r_f: float,
) -> float:
    """
    Compute Sharpe ratio under the generalized risk measure for risky-only portfolio.

    S_P = (mu w^T - r_f) / sqrt(R_P(w))

    The paper (step 6 of methodology) explicitly defines the Sharpe ratio with
    sqrt(R_P) in the denominator so the closed-form max-Sharpe formula
    sgn(B*(1+C)-A*D) * sqrt(2*Omega/Delta) is dimensionally consistent.

    Parameters
    ----------
    w   : np.ndarray (n,)
    mu  : np.ndarray (n,)
    Q   : np.ndarray (n,n)
    c   : np.ndarray (n,)
    k   : float
    r_f : float

    Returns
    -------
    float
    """
    rp = risk_risky(w, Q, c, k)
    ret = return_risky(w, mu)
    if rp < 1e-14:
        raise ValueError("Risk is zero or negative; Sharpe ratio undefined.")
    return (ret - r_f) / np.sqrt(rp)


def utility_risky(
    w: np.ndarray,
    mu: np.ndarray,
    Q: np.ndarray,
    c: np.ndarray,
    k: float,
) -> float:
    """
    Compute utility = expected return - generalized risk, for risky-only portfolio.

    U = mu w^T - R_P(w)

    Parameters
    ----------
    w   : np.ndarray (n,)
    mu  : np.ndarray (n,)
    Q   : np.ndarray (n,n)
    c   : np.ndarray (n,)
    k   : float

    Returns
    -------
    float
    """
    return return_risky(w, mu) - risk_risky(w, Q, c, k)


def utility_rf(
    w: np.ndarray,
    w_f: float,
    mu: np.ndarray,
    Q: np.ndarray,
    c: np.ndarray,
    c_f: float,
    k: float,
    r_f: float,
) -> float:
    """
    Compute utility for portfolio with risk-free asset.

    U = (mu w^T + r_f w_f) - R_P(w, w_f)

    Parameters
    ----------
    w   : np.ndarray (n,), risky weights
    w_f : float, risk-free weight
    mu  : np.ndarray (n,)
    Q   : np.ndarray (n,n)
    c   : np.ndarray (n,)
    c_f : float
    k   : float
    r_f : float

    Returns
    -------
    float
    """
    ret = return_rf(w, w_f, mu, r_f)
    rp = risk_rf(w, w_f, Q, c, c_f, k)
    return ret - rp
