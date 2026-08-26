"""
Unit and integration tests for src/propositions.py.

Validates each proposition formula against:
1. Direct portfolio evaluation
2. Paper's reported rounded values (to 2 decimal places)
3. Mathematical properties (budget constraint, frontier membership, etc.)
"""
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.synthetic_data import get_base_params
from src.scalar_invariants import compute_risky_invariants, compute_rf_invariants
from src.risk_measures import (
    risk_risky, return_risky, sharpe_generalized, utility_risky,
    risk_rf, return_rf, utility_rf,
)
from src.propositions import (
    proposition_1_global_min_risk,
    proposition_1_min_risk_formula,
    proposition_1_min_return,
    proposition_2_max_sharpe,
    proposition_3_min_risk_given_return,
    proposition_4_risky_frontier_risk,
    proposition_5_rf_frontier_return,
    proposition_5_rf_portfolio,
    proposition_6_tangency,
    proposition_8_max_utility,
    proposition_9_max_utility_rf,
)
from src.frontier import risky_frontier_grid, rf_frontier_grid


PAPER_TOL = 0.05  # tolerance for paper's rounded 2-dp values
EXACT_TOL = 1e-8  # tolerance for exact algebraic identities


@pytest.fixture(scope="module")
def setup():
    """Module-level fixture: compute all base objects once."""
    params = get_base_params()
    Q_inv = np.linalg.inv(params["Q"])
    inv = compute_risky_invariants(Q_inv, params["mu"], params["c"], params["ones"])
    rf_inv = compute_rf_invariants(
        Q_inv, params["mu"], params["c"], params["ones"],
        params["r_f"], params["c_f"], params["k"]
    )
    return {**params, "Q_inv": Q_inv, "inv": inv, "rf_inv": rf_inv}


class TestProposition1:
    """Global minimum-risk portfolio."""

    def test_budget_constraint(self, setup):
        w = proposition_1_global_min_risk(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        budget = abs(float(setup["ones"] @ w) - 1.0)
        assert budget < EXACT_TOL, f"Budget residual {budget:.2e} too large"

    def test_direct_vs_formula_risk(self, setup):
        w = proposition_1_global_min_risk(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        R_direct = risk_risky(w, setup["Q"], setup["c"], setup["k"])
        R_formula = proposition_1_min_risk_formula(setup["inv"], setup["k"])
        assert abs(R_direct - R_formula) < EXACT_TOL

    def test_paper_weights(self, setup):
        """Paper reports w_min ≈ (-0.72, 1.54, -0.67, 0.85)."""
        w = proposition_1_global_min_risk(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        paper_w = np.array([-0.72, 1.54, -0.67, 0.85])
        assert np.max(np.abs(w - paper_w)) < PAPER_TOL

    def test_paper_return(self, setup):
        """Paper reports mu_P ≈ 12.16 for w_min."""
        w = proposition_1_global_min_risk(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        mu_P = return_risky(w, setup["mu"])
        assert abs(mu_P - 12.16) < PAPER_TOL

    def test_paper_risk(self, setup):
        """Paper reports R_P ≈ 3.06 for w_min."""
        w = proposition_1_global_min_risk(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        R_P = risk_risky(w, setup["Q"], setup["c"], setup["k"])
        assert abs(R_P - 3.06) < PAPER_TOL

    def test_minimality_vs_random_feasible(self, setup):
        """w_min should have lower or equal risk than random feasible portfolios."""
        rng = np.random.default_rng(42)
        w_min = proposition_1_global_min_risk(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        R_min = risk_risky(w_min, setup["Q"], setup["c"], setup["k"])
        for _ in range(100):
            w_rand = rng.normal(size=4)
            w_rand /= w_rand.sum()
            R_rand = risk_risky(w_rand, setup["Q"], setup["c"], setup["k"])
            assert R_min <= R_rand + 1e-8


class TestProposition2:
    """Maximum Sharpe ratio portfolio."""

    def test_budget_constraint(self, setup):
        w_SR, _ = proposition_2_max_sharpe(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["rf_inv"], setup["k"]
        )
        budget = abs(float(setup["ones"] @ w_SR) - 1.0)
        assert budget < EXACT_TOL

    def test_direct_vs_formula_sharpe(self, setup):
        w_SR, S_formula = proposition_2_max_sharpe(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["rf_inv"], setup["k"]
        )
        S_direct = sharpe_generalized(
            w_SR, setup["mu"], setup["Q"], setup["c"], setup["k"], setup["r_f"]
        )
        assert abs(S_direct - S_formula) < EXACT_TOL

    def test_paper_weights(self, setup):
        """Paper reports w_SR ≈ (-1.26, 1.17, -0.97, 2.05)."""
        w_SR, _ = proposition_2_max_sharpe(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["rf_inv"], setup["k"]
        )
        paper_w = np.array([-1.26, 1.17, -0.97, 2.05])
        assert np.max(np.abs(w_SR - paper_w)) < PAPER_TOL

    def test_paper_return(self, setup):
        """Paper reports mu_P ≈ 23.38."""
        w_SR, _ = proposition_2_max_sharpe(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["rf_inv"], setup["k"]
        )
        mu_SR = return_risky(w_SR, setup["mu"])
        assert abs(mu_SR - 23.38) < PAPER_TOL

    def test_paper_risk(self, setup):
        """Paper reports R_P ≈ 6.14."""
        w_SR, _ = proposition_2_max_sharpe(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["rf_inv"], setup["k"]
        )
        R_SR = risk_risky(w_SR, setup["Q"], setup["c"], setup["k"])
        assert abs(R_SR - 6.14) < PAPER_TOL

    def test_sharpe_superior_to_min_risk(self, setup):
        """Max Sharpe should have better Sharpe than min-risk portfolio."""
        w_SR, S_SR = proposition_2_max_sharpe(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["rf_inv"], setup["k"]
        )
        w_min = proposition_1_global_min_risk(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        S_min = sharpe_generalized(
            w_min, setup["mu"], setup["Q"], setup["c"], setup["k"], setup["r_f"]
        )
        assert S_SR >= S_min - 1e-8


class TestProposition3and4:
    """Minimum-risk portfolio and risky-only frontier."""

    def test_return_constraint_satisfied(self, setup):
        """Proposition 3 portfolio should achieve target return exactly."""
        for mu_0 in [12.16, 15.0, 20.0, 25.0, 30.0]:
            w = proposition_3_min_risk_given_return(
                setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], mu_0, setup["inv"]
            )
            mu_actual = return_risky(w, setup["mu"])
            assert abs(mu_actual - mu_0) < EXACT_TOL, f"Return constraint failed at mu_0={mu_0}"

    def test_budget_constraint_satisfied(self, setup):
        """Budget constraint 1 w^T = 1."""
        for mu_0 in [15.0, 25.0, 40.0]:
            w = proposition_3_min_risk_given_return(
                setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], mu_0, setup["inv"]
            )
            budget = abs(float(setup["ones"] @ w) - 1.0)
            assert budget < EXACT_TOL

    def test_direct_risk_equals_formula(self, setup):
        """Direct risk of Prop 3 portfolio should match Prop 4 formula."""
        for mu_0 in [15.0, 20.0, 30.0, 45.0]:
            w = proposition_3_min_risk_given_return(
                setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], mu_0, setup["inv"]
            )
            R_direct = risk_risky(w, setup["Q"], setup["c"], setup["k"])
            R_formula = proposition_4_risky_frontier_risk(mu_0, setup["inv"], setup["k"])
            assert abs(R_direct - R_formula) < EXACT_TOL, \
                f"Risk mismatch at mu_0={mu_0}: direct={R_direct:.8f}, formula={R_formula:.8f}"

    def test_paper_frontier_coefficients(self, setup):
        """Frontier R_P = 0.02 mu^2 - 0.60 mu + 6.68 (approx)."""
        from src.frontier import risky_frontier_coefficients
        A, B, C = risky_frontier_coefficients(setup["inv"], setup["k"])
        assert abs(A - 0.02) < PAPER_TOL
        assert abs(B - (-0.60)) < PAPER_TOL
        assert abs(C - 6.68) < PAPER_TOL

    def test_frontier_upper_branch_formula(self, setup):
        """Verify upper branch: mu = mu_Rmin + sqrt(2d/a * (R_P - R_Pmin))."""
        inv = setup["inv"]
        k = setup["k"]
        mu_Rmin = proposition_1_min_return(inv)
        R_Pmin = proposition_1_min_risk_formula(inv, k)
        a, d = inv.a, inv.d
        for delta in [1.0, 5.0, 10.0]:
            R_P = R_Pmin + delta
            mu_upper_expected = mu_Rmin + np.sqrt(2.0 * d / a * delta)
            # Verify by solving the quadratic
            from src.frontier import risky_frontier_coefficients
            A, B, C = risky_frontier_coefficients(inv, k)
            disc = B**2 - 4.0 * A * (C - R_P)
            mu_upper_quad = (-B + np.sqrt(disc)) / (2.0 * A)
            assert abs(mu_upper_expected - mu_upper_quad) < 1e-6


class TestProposition5:
    """Risk-free frontier."""

    def test_vertex_at_lower_bound(self, setup):
        """At R_P = R_min,rf the frontier should give its vertex return."""
        Q_inv, mu, c, ones = setup["Q_inv"], setup["mu"], setup["c"], setup["ones"]
        r_f, c_f, k = setup["r_f"], setup["c_f"], setup["k"]
        from src.frontier import rf_frontier_lower_bound
        R_lb = rf_frontier_lower_bound(Q_inv, c, ones, c_f, k)
        # Both branches should coincide at the vertex
        mu_upper = proposition_5_rf_frontier_return(R_lb, Q_inv, mu, c, ones, r_f, c_f, k, "upper")
        mu_lower = proposition_5_rf_frontier_return(R_lb, Q_inv, mu, c, ones, r_f, c_f, k, "lower")
        assert abs(mu_upper - mu_lower) < EXACT_TOL

    def test_portfolio_on_frontier(self, setup):
        """Proposition 5 portfolio should lie exactly on the rf frontier."""
        Q_inv, mu, c, ones = setup["Q_inv"], setup["mu"], setup["c"], setup["ones"]
        r_f, c_f, k = setup["r_f"], setup["c_f"], setup["k"]
        for tilde_mu_0 in [2.0, 5.0, 10.0, 20.0]:
            w, w_f = proposition_5_rf_portfolio(tilde_mu_0, Q_inv, mu, c, ones, r_f, c_f)
            R_P = risk_rf(w, w_f, setup["Q"], setup["c"], setup["c_f"], setup["k"])
            mu_P = return_rf(w, w_f, mu, r_f)
            mu_frontier = proposition_5_rf_frontier_return(R_P, Q_inv, mu, c, ones, r_f, c_f, k, "upper")
            assert abs(mu_P - mu_frontier) < EXACT_TOL

    def test_paper_rf_frontier_lower_bound(self, setup):
        """Paper reports R_min,rf ≈ 1.00."""
        from src.frontier import rf_frontier_lower_bound
        R_lb = rf_frontier_lower_bound(
            setup["Q_inv"], setup["c"], setup["ones"], setup["c_f"], setup["k"]
        )
        assert abs(R_lb - 1.00) < PAPER_TOL


class TestProposition6:
    """Tangency portfolio."""

    def test_budget_constraint(self, setup):
        w_T = proposition_6_tangency(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"]
        )
        budget = abs(float(setup["ones"] @ w_T) - 1.0)
        assert budget < EXACT_TOL

    def test_tangency_on_risky_frontier(self, setup):
        """Tangency portfolio must lie on the risky-only frontier."""
        w_T = proposition_6_tangency(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"]
        )
        mu_T = return_risky(w_T, setup["mu"])
        R_T_direct = risk_risky(w_T, setup["Q"], setup["c"], setup["k"])
        R_T_formula = proposition_4_risky_frontier_risk(mu_T, setup["inv"], setup["k"])
        assert abs(R_T_direct - R_T_formula) < EXACT_TOL

    def test_tangency_on_rf_frontier(self, setup):
        """Tangency portfolio must lie on the risk-free frontier (at w_f=0)."""
        w_T = proposition_6_tangency(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"]
        )
        mu_T = return_risky(w_T, setup["mu"])
        R_T = risk_risky(w_T, setup["Q"], setup["c"], setup["k"])
        mu_rf = proposition_5_rf_frontier_return(
            R_T, setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"], setup["k"], "upper"
        )
        assert abs(mu_T - mu_rf) < EXACT_TOL

    def test_tangency_differs_from_max_sharpe(self, setup):
        """Key paper claim: tangency ≠ max Sharpe ratio portfolio."""
        w_T = proposition_6_tangency(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"]
        )
        w_SR, _ = proposition_2_max_sharpe(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["rf_inv"], setup["k"]
        )
        diff = np.linalg.norm(w_T - w_SR)
        assert diff > 1e-4, f"Tangency and max-Sharpe should differ: ||diff||={diff:.6f}"

    def test_paper_weights(self, setup):
        """Paper reports w_T ≈ (-1.03, 1.32, -0.84, 1.55)."""
        w_T = proposition_6_tangency(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"]
        )
        paper_w = np.array([-1.03, 1.32, -0.84, 1.55])
        assert np.max(np.abs(w_T - paper_w)) < PAPER_TOL

    def test_paper_return(self, setup):
        """Paper reports mu_T ≈ 18.63."""
        w_T = proposition_6_tangency(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"]
        )
        assert abs(return_risky(w_T, setup["mu"]) - 18.63) < PAPER_TOL

    def test_paper_risk(self, setup):
        """Paper reports R_T ≈ 4.09."""
        w_T = proposition_6_tangency(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"]
        )
        assert abs(risk_risky(w_T, setup["Q"], setup["c"], setup["k"]) - 4.09) < PAPER_TOL


class TestProposition8:
    """Maximum utility (risky only)."""

    def test_budget_constraint(self, setup):
        w_U, _ = proposition_8_max_utility(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        budget = abs(float(setup["ones"] @ w_U) - 1.0)
        assert budget < EXACT_TOL

    def test_direct_vs_formula_utility(self, setup):
        w_U, U_formula = proposition_8_max_utility(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        U_direct = utility_risky(w_U, setup["mu"], setup["Q"], setup["c"], setup["k"])
        assert abs(U_direct - U_formula) < EXACT_TOL

    def test_paper_weights(self, setup):
        """Paper reports w_U ≈ (-1.70, 0.87, -1.21, 3.04)."""
        w_U, _ = proposition_8_max_utility(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        paper_w = np.array([-1.70, 0.87, -1.21, 3.04])
        assert np.max(np.abs(w_U - paper_w)) < PAPER_TOL

    def test_paper_return(self, setup):
        """Paper reports mu_U ≈ 32.59."""
        w_U, _ = proposition_8_max_utility(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        assert abs(return_risky(w_U, setup["mu"]) - 32.59) < PAPER_TOL

    def test_paper_risk(self, setup):
        """Paper reports R_U ≈ 13.28."""
        w_U, _ = proposition_8_max_utility(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        assert abs(risk_risky(w_U, setup["Q"], setup["c"], setup["k"]) - 13.28) < PAPER_TOL

    def test_utility_beats_other_risky_portfolios(self, setup):
        """Max utility risky should have higher or equal utility vs feasible alternatives."""
        w_U, _ = proposition_8_max_utility(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        U_max = utility_risky(w_U, setup["mu"], setup["Q"], setup["c"], setup["k"])
        rng = np.random.default_rng(0)
        for _ in range(100):
            w_rand = rng.normal(size=4)
            w_rand /= w_rand.sum()
            U_rand = utility_risky(w_rand, setup["mu"], setup["Q"], setup["c"], setup["k"])
            assert U_max >= U_rand - 1e-8


class TestProposition9:
    """Maximum utility with risk-free asset."""

    def test_budget_constraint(self, setup):
        w_UF, w_f, _ = proposition_9_max_utility_rf(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"], setup["k"]
        )
        total = float(setup["ones"] @ w_UF) + w_f
        assert abs(total - 1.0) < EXACT_TOL

    def test_direct_vs_formula_utility(self, setup):
        w_UF, w_f, U_formula = proposition_9_max_utility_rf(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"], setup["k"]
        )
        U_direct = utility_rf(
            w_UF, w_f, setup["mu"], setup["Q"], setup["c"], setup["c_f"], setup["k"], setup["r_f"]
        )
        assert abs(U_direct - U_formula) < EXACT_TOL

    def test_paper_weights(self, setup):
        """Paper reports (w_UF, w_f) ≈ (-0.67, 1.00, 0.00, 4.33, -3.67)."""
        w_UF, w_f, _ = proposition_9_max_utility_rf(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"], setup["k"]
        )
        paper_risky = np.array([-0.67, 1.00, 0.00, 4.33])
        paper_rf = -3.67
        assert np.max(np.abs(w_UF - paper_risky)) < PAPER_TOL
        assert abs(w_f - paper_rf) < PAPER_TOL

    def test_paper_return(self, setup):
        """Paper reports mu_UF ≈ 60.67."""
        w_UF, w_f, _ = proposition_9_max_utility_rf(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"], setup["k"]
        )
        mu_P = return_rf(w_UF, w_f, setup["mu"], setup["r_f"])
        assert abs(mu_P - 60.67) < PAPER_TOL

    def test_paper_risk(self, setup):
        """Paper reports R_UF ≈ 31.77."""
        w_UF, w_f, _ = proposition_9_max_utility_rf(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"], setup["k"]
        )
        R_P = risk_rf(w_UF, w_f, setup["Q"], setup["c"], setup["c_f"], setup["k"])
        assert abs(R_P - 31.77) < PAPER_TOL

    def test_rf_utility_exceeds_risky_utility(self, setup):
        """With more investment flexibility, rf utility should exceed risky-only utility."""
        w_UF, w_f, U_rf = proposition_9_max_utility_rf(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"],
            setup["r_f"], setup["c_f"], setup["k"]
        )
        _, U_risky = proposition_8_max_utility(
            setup["Q_inv"], setup["mu"], setup["c"], setup["ones"], setup["inv"], setup["k"]
        )
        assert U_rf >= U_risky - 1e-8
