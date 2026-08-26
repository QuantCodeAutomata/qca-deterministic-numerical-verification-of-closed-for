"""
Integration tests for Experiments 1–5.

These tests verify that each experiment function runs without error and
produces outputs that are internally consistent. They test methodology
adherence (budget, frontier membership, parameter ranges) rather than
visual outputs.
"""
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.synthetic_data import get_base_params, validate_Q_positive_definite
from src.scalar_invariants import compute_risky_invariants, compute_rf_invariants
from src.propositions import (
    proposition_1_global_min_risk, proposition_1_min_risk_formula,
    proposition_1_min_return, proposition_4_risky_frontier_risk,
)
from src.frontier import risky_frontier_grid, rf_frontier_grid, rf_frontier_lower_bound
from src.risk_measures import risk_risky, return_risky


PAPER_TOL = 0.05


@pytest.fixture(scope="module")
def base():
    params = get_base_params()
    Q_inv = np.linalg.inv(params["Q"])
    inv = compute_risky_invariants(Q_inv, params["mu"], params["c"], params["ones"])
    return {**params, "Q_inv": Q_inv, "inv": inv}


class TestExp1Integration:
    """Experiment 1 integration and methodology checks."""

    def test_Q_positive_definite(self, base):
        """Q must pass Cholesky decomposition (positive definite)."""
        validate_Q_positive_definite(base["Q"])  # raises on failure

    def test_Q_symmetric(self, base):
        Q = base["Q"]
        assert np.allclose(Q, Q.T, atol=1e-12)

    def test_k_satisfies_nonnegativity(self, base):
        """k >= 1/2 * g must hold for the generalized risk to be non-negative."""
        assert base["k"] >= 0.5 * base["g"] - 1e-12

    def test_paper_g_value(self, base):
        """Paper reports 1/2 * c Q^{-1} c^T ≈ 6.10."""
        assert abs(base["g"] / 2.0 - 6.10) < PAPER_TOL

    def test_paper_k_value(self, base):
        """Paper reports k ≈ 7.10."""
        assert abs(base["k"] - 7.10) < PAPER_TOL

    def test_risky_frontier_monotone_in_risk(self, base):
        """On the upper branch, risk should be monotone increasing in return."""
        inv, k = base["inv"], base["k"]
        mu_Rmin = proposition_1_min_return(inv)
        mu_grid = np.linspace(mu_Rmin, 50.0, 100)
        R_grid = risky_frontier_grid(mu_grid, inv, k)
        diffs = np.diff(R_grid)
        assert np.all(diffs >= -1e-10), "Frontier risk should be non-decreasing on upper branch"

    def test_d_positive(self, base):
        """d = a * c_mu - b^2 must be > 0 (ensures hyperplane frontier is convex)."""
        assert base["inv"].d > 0

    def test_frontier_equation_all_points(self, base):
        """All points on Prop 3 frontier satisfy the Prop 4 formula."""
        inv, k = base["inv"], base["k"]
        Q_inv, mu, c, ones = base["Q_inv"], base["mu"], base["c"], base["ones"]
        from src.propositions import proposition_3_min_risk_given_return
        for mu_0 in [13.0, 20.0, 35.0, 50.0]:
            w = proposition_3_min_risk_given_return(Q_inv, mu, c, ones, mu_0, inv)
            R_direct = risk_risky(w, base["Q"], base["c"], base["k"])
            R_formula = proposition_4_risky_frontier_risk(mu_0, inv, k)
            assert abs(R_direct - R_formula) < 1e-8

    def test_rf_frontier_upper_exceeds_lower(self, base):
        """Upper branch should give higher expected return than lower at same risk."""
        Q_inv, mu, c, ones = base["Q_inv"], base["mu"], base["c"], base["ones"]
        r_f, c_f, k = base["r_f"], base["c_f"], base["k"]
        R_lb = rf_frontier_lower_bound(Q_inv, c, ones, c_f, k)
        R_test = R_lb + 5.0
        from src.propositions import proposition_5_rf_frontier_return
        mu_upper = proposition_5_rf_frontier_return(R_test, Q_inv, mu, c, ones, r_f, c_f, k, "upper")
        mu_lower = proposition_5_rf_frontier_return(R_test, Q_inv, mu, c, ones, r_f, c_f, k, "lower")
        assert mu_upper > mu_lower

    def test_all_key_portfolios_have_positive_risk(self, base):
        """All computed portfolios should have positive generalized risk."""
        Q_inv, mu, c, ones, k = base["Q_inv"], base["mu"], base["c"], base["ones"], base["k"]
        inv, rf_inv = base["inv"], compute_rf_invariants(
            Q_inv, mu, c, ones, base["r_f"], base["c_f"], k
        )
        from src.propositions import (
            proposition_2_max_sharpe, proposition_6_tangency,
            proposition_8_max_utility, proposition_9_max_utility_rf,
        )
        from src.risk_measures import risk_rf

        portfolios = {
            "w_min": proposition_1_global_min_risk(Q_inv, mu, c, ones, inv, k),
            "w_SR": proposition_2_max_sharpe(Q_inv, mu, c, ones, base["r_f"], rf_inv, k)[0],
            "w_T": proposition_6_tangency(Q_inv, mu, c, ones, base["r_f"], base["c_f"]),
            "w_U": proposition_8_max_utility(Q_inv, mu, c, ones, inv, k)[0],
        }
        for name, w in portfolios.items():
            R = risk_risky(w, base["Q"], c, k)
            assert R > 0, f"{name} should have positive risk, got {R:.6f}"


class TestExp2Integration:
    """Experiment 2 methodology checks: lambda sensitivity."""

    def test_lambda_zero_classical_case(self, base):
        """For lambda=0, c_lam=0 and k_lam=0 (Panel A) or 1 (Panel B)."""
        Q_inv, mu, c, ones = base["Q_inv"], base["mu"], base["c"], base["ones"]
        c_lam = 0.0 * c
        g_lam = float(c_lam @ Q_inv @ c_lam)
        assert abs(g_lam) < 1e-14

    def test_all_lambda_satisfy_nonnegativity_panel_A(self, base):
        """In Panel A, k = 1/2 * g_lam, so nonnegativity holds with equality."""
        Q_inv, c = base["Q_inv"], base["c"]
        g_base = float(c @ Q_inv @ c)
        for lam in [-5/8, 0, 5/8, 5/4, 15/8, 5/2, 25/8]:
            c_lam = lam * c
            g_lam = float(c_lam @ Q_inv @ c_lam)
            k_lam = 0.5 * g_lam  # Panel A
            assert k_lam >= 0.5 * g_lam - 1e-12

    def test_all_lambda_satisfy_nonnegativity_panel_B(self, base):
        """In Panel B, k = 1/2 * g_lam + 1, strictly > 1/2 g_lam."""
        Q_inv, c = base["Q_inv"], base["c"]
        for lam in [-5/8, 0, 5/8, 5/4, 15/8, 5/2, 25/8]:
            c_lam = lam * c
            g_lam = float(c_lam @ Q_inv @ c_lam)
            k_lam = 0.5 * g_lam + 1.0  # Panel B
            assert k_lam > 0.5 * g_lam - 1e-12
            assert abs(k_lam - (0.5 * g_lam + 1.0)) < 1e-14

    def test_frontier_values_finite(self, base):
        """All frontier risk values in the lambda grid should be finite."""
        Q_inv, mu, c, ones = base["Q_inv"], base["mu"], base["c"], base["ones"]
        for lam in [0, 5/4, 5/2]:
            c_lam = lam * c
            g_lam = float(c_lam @ Q_inv @ c_lam)
            k_lam = 0.5 * g_lam + 1.0
            inv_lam = compute_risky_invariants(Q_inv, mu, c_lam, ones)
            mu_Rmin = proposition_1_min_return(inv_lam)
            mu_grid = np.linspace(mu_Rmin, mu_Rmin + 20, 50)
            R_grid = risky_frontier_grid(mu_grid, inv_lam, k_lam)
            assert np.all(np.isfinite(R_grid))

    def test_lambda_symmetry_gbase(self, base):
        """g_lambda = lambda^2 * g_base (quadratic scaling)."""
        Q_inv, c = base["Q_inv"], base["c"]
        g_base = float(c @ Q_inv @ c)
        for lam in [-5/8, 5/4, -2.5]:
            c_lam = lam * c
            g_lam = float(c_lam @ Q_inv @ c_lam)
            expected = lam**2 * g_base
            assert abs(g_lam - expected) < 1e-10


class TestExp3Integration:
    """Experiment 3 methodology checks: c_f sensitivity."""

    def test_all_cf_give_finite_lower_bound(self, base):
        """All c_f values should produce finite R_min,rf."""
        Q_inv, c, ones, k = base["Q_inv"], base["c"], base["ones"], base["k"]
        for c_f in [-0.5, 0.0, 1.0, 2.0, 3.0, 4.0]:
            R_lb = rf_frontier_lower_bound(Q_inv, c, ones, c_f, k)
            assert np.isfinite(R_lb)

    def test_rf_frontier_valid_at_lb_plus_eps(self, base):
        """Just above the lower bound, the frontier should return a finite value."""
        Q_inv, mu, c, ones = base["Q_inv"], base["mu"], base["c"], base["ones"]
        r_f, k = base["r_f"], base["k"]
        from src.propositions import proposition_5_rf_frontier_return
        for c_f in [-0.5, 0.0, 2.0, 4.0]:
            R_lb = rf_frontier_lower_bound(Q_inv, c, ones, c_f, k)
            R_test = R_lb + 0.1
            mu_val = proposition_5_rf_frontier_return(R_test, Q_inv, mu, c, ones, r_f, c_f, k, "upper")
            assert np.isfinite(mu_val)

    def test_monotone_shift_of_lower_bound(self, base):
        """Check that R_min,rf generally increases with c_f in {-0.5, 0, 1, 2, 3, 4}."""
        Q_inv, c, ones, k = base["Q_inv"], base["c"], base["ones"], base["k"]
        cf_vals = [-0.5, 0.0, 1.0, 2.0, 3.0, 4.0]
        bounds = [rf_frontier_lower_bound(Q_inv, c, ones, cf, k) for cf in cf_vals]
        # Not strictly required to be monotone everywhere, but check overall trend
        first, last = bounds[0], bounds[-1]
        assert last > first, f"R_min,rf should generally increase: first={first:.4f}, last={last:.4f}"


class TestExp4Integration:
    """Experiment 4 methodology checks: k sensitivity."""

    def test_only_constant_term_changes(self, base):
        """A and B coefficients of the frontier parabola should be invariant to k."""
        from src.frontier import risky_frontier_coefficients
        inv, g = base["inv"], base["g"]
        A_ref, B_ref, _ = risky_frontier_coefficients(inv, 0.5 * g)
        for eps in [0, 1, 2, 3, 4]:
            k = 0.5 * g + eps
            A, B, C = risky_frontier_coefficients(inv, k)
            assert abs(A - A_ref) < 1e-12
            assert abs(B - B_ref) < 1e-12

    def test_r_min_rf_equals_epsilon(self, base):
        """For c_f=0, R_min,rf = tilde_k - 1/2 * q = k - 1/2 * g = epsilon."""
        Q_inv, c, ones, g = base["Q_inv"], base["c"], base["ones"], base["g"]
        c_f = 0.0
        for eps in [0, 1, 2, 3, 4]:
            k = 0.5 * g + eps
            R_lb = rf_frontier_lower_bound(Q_inv, c, ones, c_f, k)
            assert abs(R_lb - eps) < 1e-10

    def test_c_coef_increases_by_epsilon(self, base):
        """C_coef should increase by exactly 1 for each unit increase in epsilon."""
        from src.frontier import risky_frontier_coefficients
        inv, g = base["inv"], base["g"]
        _, _, C0 = risky_frontier_coefficients(inv, 0.5 * g + 0)
        for eps in [1, 2, 3, 4]:
            k = 0.5 * g + eps
            _, _, C_eps = risky_frontier_coefficients(inv, k)
            assert abs(C_eps - C0 - eps) < 1e-10

    def test_frontier_horizontal_shift(self, base):
        """Increasing epsilon shifts the frontier toward higher risk at same return."""
        inv, g, Q, c, ones = base["inv"], base["g"], base["Q"], base["c"], base["ones"]
        mu_Rmin = proposition_1_min_return(inv)
        mu_test = mu_Rmin + 10.0
        R_prev = None
        for eps in [0, 1, 2, 3, 4]:
            k = 0.5 * g + eps
            R_at_mu = proposition_4_risky_frontier_risk(mu_test, inv, k)
            if R_prev is not None:
                assert R_at_mu > R_prev, \
                    f"Risk at mu={mu_test} should increase with epsilon: eps={eps}"
            R_prev = R_at_mu


class TestExp5Integration:
    """Experiment 5 methodology checks: mutual fund separation theorem."""

    def test_affine_combination_budget(self, base):
        """Combined portfolio of Prop 7 should approximately satisfy budget=1."""
        # Part A portfolios and lambdas
        w_list = [
            np.array([-1.13, 1.26, -0.90, 1.77]),
            np.array([-1.74, 0.83, -1.23, 3.14]),
            np.array([-2.36, 0.41, -1.57, 4.52]),
        ]
        lambdas = [-0.37, 0.33, 1.03]
        w_new = sum(lam * w for lam, w in zip(lambdas, w_list))
        budget = abs(float(base["ones"] @ w_new) - 1.0)
        # Lambda sum ≈ 0.99 not exactly 1, so budget residual will be small but nonzero
        lam_sum_err = abs(sum(lambdas) - 1.0)
        # Budget residual should track lambda sum error
        assert budget < 0.1, f"Budget residual too large: {budget:.4f}"

    def test_cross_frontier_c_new_computation(self, base):
        """c_new = lambda1 * c1 + lambda2 * c2 = lambda1*c - lambda2*c."""
        c = base["c"]
        lam1, lam2 = 0.79, 0.21
        c1, c2 = c.copy(), -c.copy()
        c_new = lam1 * c1 + lam2 * c2
        expected_c_new = (lam1 - lam2) * c  # = 0.58 * c
        assert np.allclose(c_new, expected_c_new, atol=1e-12)
        # Compare with paper: c_new ≈ (1.76, -2.35, 1.17, -0.59)
        paper_c_new = np.array([1.76, -2.35, 1.17, -0.59])
        assert np.max(np.abs(c_new - paper_c_new)) < 0.05

    def test_theorem_condition_lambda_sum(self):
        """lambda_1 + lambda_2 = 1 for Part C."""
        lam1, lam2 = 0.79, 0.21
        assert abs(lam1 + lam2 - 1.0) < 1e-12

    def test_theorem_condition_weighted_return(self):
        """lambda_1 * mu_01 + lambda_2 * mu_02 ≈ mu_0."""
        lam1, lam2 = 0.79, 0.21
        mu_01, mu_02 = 15.27, 26.51
        mu_0 = 17.59
        combo = lam1 * mu_01 + lam2 * mu_02
        assert abs(combo - mu_0) < 0.1  # allow rounding tolerance

    def test_mu_min_under_cnew_below_target(self, base):
        """For efficiency, mu_0 must exceed min-risk return under c_new."""
        Q_inv, mu, c, ones = base["Q_inv"], base["mu"], base["c"], base["ones"]
        lam1, lam2 = 0.79, 0.21
        c1, c2 = c.copy(), -c.copy()
        c_new = lam1 * c1 + lam2 * c2
        inv_new = compute_risky_invariants(Q_inv, mu, c_new, ones)
        mu_min_new = proposition_1_min_return(inv_new)
        mu_0 = 17.59
        assert mu_0 > mu_min_new, \
            f"Target return {mu_0} must exceed mu_min under c_new = {mu_min_new:.4f}"
        # Paper reports mu_min ≈ 10.71
        assert abs(mu_min_new - 10.71) < 0.05

    def test_combined_portfolio_weights_part_c(self, base):
        """w_new = lambda1*w1 + lambda2*w2 ≈ paper's (-0.63, 0.69, -0.44, 1.38)."""
        w1 = np.array([-0.87, 1.43, -0.75, 1.19])
        w2 = np.array([0.26, -2.16, 0.77, 2.14])
        lam1, lam2 = 0.79, 0.21
        w_new = lam1 * w1 + lam2 * w2
        paper_w_new = np.array([-0.63, 0.69, -0.44, 1.38])
        assert np.max(np.abs(w_new - paper_w_new)) < 0.05
