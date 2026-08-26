"""
Unit tests for src/risk_measures.py.

Tests validate correct computation of the generalized risk measure
R_P(w) = 1/2 w Q w^T + c w^T + k and related portfolio metrics.
"""
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.synthetic_data import get_base_params
from src.risk_measures import (
    risk_risky, return_risky, sharpe_generalized, utility_risky,
    risk_rf, return_rf, utility_rf,
)


@pytest.fixture
def base():
    """Return base synthetic parameters."""
    params = get_base_params()
    Q_inv = np.linalg.inv(params["Q"])
    params["Q_inv"] = Q_inv
    return params


class TestRiskRisky:
    def test_known_uniform_portfolio(self, base):
        """For equal-weight portfolio, risk should be > 0."""
        w = base["ones"] / 4.0
        R = risk_risky(w, base["Q"], base["c"], base["k"])
        assert R > 0, "Generalized risk must be > 0 for equal-weight portfolio"

    def test_quadratic_term_only_when_c_zero_k_zero(self, base):
        """When c=0, k=0, risk reduces to classical 1/2 w Q w^T."""
        n = base["n"]
        Q = base["Q"]
        w = np.array([0.25, 0.25, 0.25, 0.25])
        c_zero = np.zeros(n)
        k_zero = 0.0
        R_gen = risk_risky(w, Q, c_zero, k_zero)
        R_classical = 0.5 * float(w @ Q @ w)
        assert abs(R_gen - R_classical) < 1e-12

    def test_k_additive_shift(self, base):
        """Changing k by delta shifts risk by exactly delta."""
        w = base["ones"] / 4.0
        Q, c, k = base["Q"], base["c"], base["k"]
        delta = 3.14
        R1 = risk_risky(w, Q, c, k)
        R2 = risk_risky(w, Q, c, k + delta)
        assert abs(R2 - R1 - delta) < 1e-12

    def test_linear_term_contribution(self, base):
        """Linear term c w^T adds c @ w to risk vs c=0."""
        n, Q, c, k = base["n"], base["Q"], base["c"], base["k"]
        w = np.array([1.0, 0.0, 0.0, 0.0])
        R_with_c = risk_risky(w, Q, c, k)
        R_no_c = risk_risky(w, Q, np.zeros(n), k)
        expected_diff = float(c @ w)
        assert abs((R_with_c - R_no_c) - expected_diff) < 1e-12

    def test_single_asset_closed_form(self):
        """Single-asset case: R = 1/2 q^2 + c*w + k, verify closed form."""
        Q_1d = np.array([[4.0]])
        c_1d = np.array([2.0])
        w_1d = np.array([0.5])
        k = 1.0
        R = risk_risky(w_1d, Q_1d, c_1d, k)
        expected = 0.5 * 4.0 * 0.5**2 + 2.0 * 0.5 + 1.0  # 0.5 + 1.0 + 1.0 = 2.5
        assert abs(R - expected) < 1e-12

    def test_extreme_weights(self, base):
        """Extreme short positions should still return finite risk."""
        w = np.array([-10.0, 5.0, 3.0, 3.0])
        R = risk_risky(w, base["Q"], base["c"], base["k"])
        assert np.isfinite(R)


class TestReturnRisky:
    def test_expected_return_computation(self, base):
        """mu w^T for equal-weight portfolio."""
        mu = base["mu"]
        w = base["ones"] / 4.0
        ret = return_risky(w, mu)
        expected = float(mu.mean())
        assert abs(ret - expected) < 1e-12

    def test_single_asset_return(self):
        """Single asset at full weight returns its own mu."""
        mu = np.array([5.0, 10.0, 15.0, 20.0])
        w = np.array([1.0, 0.0, 0.0, 0.0])
        assert abs(return_risky(w, mu) - 5.0) < 1e-12
        w = np.array([0.0, 0.0, 0.0, 1.0])
        assert abs(return_risky(w, mu) - 20.0) < 1e-12

    def test_linearity_in_weights(self, base):
        """Return is linear: return(w1+w2) = return(w1) + return(w2)."""
        mu = base["mu"]
        w1 = np.array([0.4, 0.3, 0.2, 0.1])
        w2 = np.array([0.1, 0.1, 0.1, 0.1])
        assert abs(return_risky(w1 + w2, mu) - (return_risky(w1, mu) + return_risky(w2, mu))) < 1e-12


class TestSharpeGeneralized:
    def test_positive_excess_return(self, base):
        """Sharpe should be positive for portfolios with return > r_f."""
        params = base
        w = params["ones"] / 4.0
        R = risk_risky(w, params["Q"], params["c"], params["k"])
        ret = return_risky(w, params["mu"])
        if ret > params["r_f"] and R > 0:
            S = sharpe_generalized(w, params["mu"], params["Q"], params["c"], params["k"], params["r_f"])
            assert S > 0

    def test_sharpe_formula(self, base):
        """Manual computation matches sharpe_generalized function (uses sqrt(R_P) denominator)."""
        w = base["ones"] / 4.0
        mu, Q, c, k, r_f = base["mu"], base["Q"], base["c"], base["k"], base["r_f"]
        ret = return_risky(w, mu)
        rp = risk_risky(w, Q, c, k)
        expected = (ret - r_f) / np.sqrt(rp)   # paper uses sqrt(R_P)
        result = sharpe_generalized(w, mu, Q, c, k, r_f)
        assert abs(result - expected) < 1e-12

    def test_zero_risk_raises(self, base):
        """Zero risk should raise ValueError."""
        n = base["n"]
        Q_diag = np.eye(n)
        c_zero = np.zeros(n)
        # k < 0 => risk can be zero; force zero by choosing w to cancel terms
        # Instead use direct zero-risk scenario
        with pytest.raises((ValueError, ZeroDivisionError, FloatingPointError)):
            # Construct a degenerate case
            w = np.zeros(n)
            sharpe_generalized(w, base["mu"], Q_diag, c_zero, k=0.0, r_f=0.0)


class TestUtilityRisky:
    def test_utility_is_return_minus_risk(self, base):
        """U = return - risk by definition."""
        w = base["ones"] / 4.0
        mu, Q, c, k = base["mu"], base["Q"], base["c"], base["k"]
        U = utility_risky(w, mu, Q, c, k)
        expected = return_risky(w, mu) - risk_risky(w, Q, c, k)
        assert abs(U - expected) < 1e-12

    def test_utility_changes_with_k(self, base):
        """Higher k reduces utility (increases risk)."""
        w = base["ones"] / 4.0
        mu, Q, c, k = base["mu"], base["Q"], base["c"], base["k"]
        U1 = utility_risky(w, mu, Q, c, k)
        U2 = utility_risky(w, mu, Q, c, k + 5.0)
        assert U2 < U1


class TestRiskRF:
    def test_zero_rf_weight_matches_risky_only(self, base):
        """With w_f=0, risk_rf should equal risk_risky (when c_f=0)."""
        w = base["ones"] / 4.0
        Q, c, k, c_f = base["Q"], base["c"], base["k"], base["c_f"]
        R_risky_only = risk_risky(w, Q, c, k)
        R_rf = risk_rf(w, 0.0, Q, c, c_f, k)
        assert abs(R_risky_only - R_rf) < 1e-12

    def test_rf_weight_effect(self, base):
        """Risk-free asset weight affects risk only through c_f term."""
        w = base["ones"] / 4.0
        Q, c, k = base["Q"], base["c"], base["k"]
        c_f_nonzero = 2.0
        R0 = risk_rf(w, 0.0, Q, c, 0.0, k)
        R1 = risk_rf(w, 0.5, Q, c, c_f_nonzero, k)
        # When c_f != 0, tilde_c = c - c_f*ones and tilde_k = k + c_f
        tilde_c = c - c_f_nonzero * base["ones"]
        tilde_k = k + c_f_nonzero
        expected = 0.5 * float(w @ Q @ w) + float(tilde_c @ w) + tilde_k
        assert abs(R1 - expected) < 1e-12

    def test_budget_invariance_of_risk(self, base):
        """Changing rf weight while keeping risky weights fixed changes risk by c_f * delta_wf."""
        w = np.array([0.4, 0.3, 0.2, 0.1])
        Q, c, k = base["Q"], base["c"], base["k"]
        c_f = 1.5
        R1 = risk_rf(w, 0.0, Q, c, c_f, k)
        R2 = risk_rf(w, 1.0, Q, c, c_f, k)
        # tilde_k increases by c_f, but tilde_c w^T decreases by c_f * ones @ w
        # Net change: c_f - c_f * ones@w = c_f * (1 - sum(w))
        diff_expected = c_f * (1.0 - float(base["ones"] @ w))
        assert abs((R2 - R1) - diff_expected) < 1e-12
