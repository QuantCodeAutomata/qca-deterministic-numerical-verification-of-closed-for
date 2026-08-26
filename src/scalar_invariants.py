"""
Scalar invariant computations for generalized Markowitz portfolio theory.

All invariants are derived from Q^{-1}, mu, c, and 1 (vector of ones).
Custom implementations — Context7 found no library equivalent for the
generalized linear-adjustment quadratic risk measure.
"""
import numpy as np
from typing import NamedTuple


class RiskyInvariants(NamedTuple):
    """Scalar invariants for the risky-only frontier."""
    a: float      # 1 Q^{-1} 1^T
    b: float      # 1 Q^{-1} mu^T
    c_mu: float   # mu Q^{-1} mu^T
    d: float      # a * c_mu - b^2
    e: float      # mu Q^{-1} c^T
    f: float      # 1 Q^{-1} c^T
    g: float      # c Q^{-1} c^T


class RFInvariants(NamedTuple):
    """Scalar invariants for the risk-free extension."""
    p: float      # tilde_mu Q^{-1} tilde_mu^T
    q: float      # tilde_c Q^{-1} tilde_c^T
    s: float      # tilde_mu Q^{-1} tilde_c^T
    A: float      # 1 Q^{-1} 1^T  (same as a)
    B: float      # 1 Q^{-1} tilde_mu^T
    C: float      # c Q^{-1} 1^T  (= f)
    D: float      # c Q^{-1} tilde_mu^T
    E: float      # c Q^{-1} c^T  (= g)
    F: float      # tilde_mu Q^{-1} tilde_mu^T  (= p)
    Delta: float  # (1+C)^2 - A*(E - 2k)
    Omega: float  # Sharpe-ratio denominator term


def compute_risky_invariants(
    Q_inv: np.ndarray,
    mu: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
) -> RiskyInvariants:
    """
    Compute scalar invariants for the risky-only efficient frontier.

    Parameters
    ----------
    Q_inv : np.ndarray (n,n), inverse of the risk matrix Q
    mu    : np.ndarray (n,), expected return vector
    c     : np.ndarray (n,), linear adjustment vector
    ones  : np.ndarray (n,), vector of ones

    Returns
    -------
    RiskyInvariants namedtuple with fields a,b,c_mu,d,e,f,g
    """
    a = float(ones @ Q_inv @ ones)      # 1 Q^{-1} 1^T
    b = float(ones @ Q_inv @ mu)        # 1 Q^{-1} mu^T
    c_mu = float(mu @ Q_inv @ mu)       # mu Q^{-1} mu^T
    d = a * c_mu - b**2                  # a*c_mu - b^2  (> 0 by Cauchy-Schwarz)
    e = float(mu @ Q_inv @ c)           # mu Q^{-1} c^T
    f = float(ones @ Q_inv @ c)         # 1 Q^{-1} c^T
    g = float(c @ Q_inv @ c)            # c Q^{-1} c^T
    return RiskyInvariants(a=a, b=b, c_mu=c_mu, d=d, e=e, f=f, g=g)


def compute_rf_invariants(
    Q_inv: np.ndarray,
    mu: np.ndarray,
    c: np.ndarray,
    ones: np.ndarray,
    r_f: float,
    c_f: float,
    k: float,
) -> RFInvariants:
    """
    Compute scalar invariants for the risk-free extended frontier.

    Defines:
        tilde_mu = mu - r_f * ones
        tilde_c  = c  - c_f * ones
        tilde_k  = k  + c_f

    Parameters
    ----------
    Q_inv : np.ndarray (n,n)
    mu    : np.ndarray (n,)
    c     : np.ndarray (n,)
    ones  : np.ndarray (n,)
    r_f   : float, risk-free rate
    c_f   : float, risk-free linear adjustment
    k     : float, additive risk constant

    Returns
    -------
    RFInvariants namedtuple
    """
    tilde_mu = mu - r_f * ones
    tilde_c = c - c_f * ones

    # Proposition 5 frontier invariants
    p = float(tilde_mu @ Q_inv @ tilde_mu)  # tilde_mu Q^{-1} tilde_mu^T
    q = float(tilde_c @ Q_inv @ tilde_c)    # tilde_c Q^{-1} tilde_c^T
    s = float(tilde_mu @ Q_inv @ tilde_c)   # tilde_mu Q^{-1} tilde_c^T

    # Proposition 2 (Sharpe ratio) invariants
    A = float(ones @ Q_inv @ ones)          # 1 Q^{-1} 1^T
    B = float(ones @ Q_inv @ tilde_mu)      # 1 Q^{-1} tilde_mu^T
    C = float(c @ Q_inv @ ones)             # c Q^{-1} 1^T  (= f)
    D = float(c @ Q_inv @ tilde_mu)         # c Q^{-1} tilde_mu^T
    E = float(c @ Q_inv @ c)               # c Q^{-1} c^T  (= g)
    F = p                                    # tilde_mu Q^{-1} tilde_mu^T

    Delta = (1.0 + C)**2 - A * (E - 2.0 * k)
    Omega = (
        (2.0 * k - E) * (A * F - B**2)
        + F * (1.0 + C)**2
        - 2.0 * B * D * (1.0 + C)
        + A * D**2
    )

    return RFInvariants(
        p=p, q=q, s=s,
        A=A, B=B, C=C, D=D, E=E, F=F,
        Delta=Delta, Omega=Omega,
    )
