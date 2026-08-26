"""
Experiment 1: Deterministic Numerical Verification of Closed-Form
Generalized Markowitz Results in the Base Synthetic Example.

Validates Propositions 1, 2, 3, 4, 5, 6, 8, and 9 numerically.
Reproduces paper's Table 1 and Table 2 values.
Demonstrates tangency portfolio ≠ maximum Sharpe ratio portfolio.

No market data required — purely synthetic deterministic computation.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from src.synthetic_data import get_base_params, validate_Q_positive_definite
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
from src.frontier import (
    risky_frontier_coefficients,
    risky_frontier_grid,
    rf_frontier_grid,
    rf_frontier_lower_bound,
)
from src.validation import check_budget, check_frontier_membership_risky

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_experiment_1() -> dict:
    """
    Execute all sub-computations for Experiment 1 and return results dict.
    """
    # ── Step 1: Load and validate parameters ──────────────────────────────────
    params = get_base_params()
    n, mu, Q, c, r_f, c_f, k, g = (
        params["n"], params["mu"], params["Q"], params["c"],
        params["r_f"], params["c_f"], params["k"], params["g"],
    )
    ones = params["ones"]

    print("=" * 70)
    print("EXPERIMENT 1: Base Synthetic Verification")
    print("=" * 70)
    print(f"n={n}, r_f={r_f}, c_f={c_f}")
    print(f"mu = {mu}")
    print(f"c  = {c}")
    print(f"Q  =\n{Q}")
    print(f"\n1/2 * c Q^{{-1}} c^T = {g/2:.6f}  (paper reports ≈ 6.10)")
    print(f"k = {k:.6f}  (paper reports ≈ 7.10)")

    # ── Validate Q is symmetric positive definite ─────────────────────────────
    validate_Q_positive_definite(Q)
    eigs = np.linalg.eigvalsh(Q)
    print(f"\nQ eigenvalues: {eigs}  (all > 0 ✓)")

    # ── Step 2: Compute Q^{-1} and scalar invariants ──────────────────────────
    Q_inv = np.linalg.inv(Q)
    inv = compute_risky_invariants(Q_inv, mu, c, ones)
    rf_inv = compute_rf_invariants(Q_inv, mu, c, ones, r_f, c_f, k)

    print("\n── Scalar Invariants ──")
    print(f"a    = {inv.a:.6f}")
    print(f"b    = {inv.b:.6f}")
    print(f"c_mu = {inv.c_mu:.6f}")
    print(f"d    = {inv.d:.6f}")
    print(f"e    = {inv.e:.6f}")
    print(f"f    = {inv.f:.6f}")
    print(f"g    = {inv.g:.6f}")

    results = {}

    # ── Step 3 / Proposition 1: Global minimum-risk portfolio ──────────────────
    print("\n── Proposition 1: Global Minimum-Risk Portfolio ──")
    w_min = proposition_1_global_min_risk(Q_inv, mu, c, ones, inv, k)
    mu_min = return_risky(w_min, mu)
    R_min_direct = risk_risky(w_min, Q, c, k)
    R_min_formula = proposition_1_min_risk_formula(inv, k)
    mu_Rmin = proposition_1_min_return(inv)
    budget_res = check_budget(w_min, label="w_min")

    print(f"w_min = {np.round(w_min, 4)}  (paper: [-0.72, 1.54, -0.67, 0.85])")
    print(f"mu_P  = {mu_min:.4f}  (paper: 12.16)")
    print(f"R_P (direct) = {R_min_direct:.4f}  (paper: 3.06)")
    print(f"R_P (formula) = {R_min_formula:.4f}")
    print(f"mu_Rmin = {mu_Rmin:.4f}")
    print(f"Budget residual = {budget_res:.2e}")
    print(f"|direct - formula| = {abs(R_min_direct - R_min_formula):.2e}")

    results["w_min"] = w_min
    results["mu_min"] = mu_min
    results["R_min"] = R_min_direct

    # ── Step 4 / Proposition 2: Maximum Sharpe Ratio Portfolio ─────────────────
    print("\n── Proposition 2: Maximum Sharpe Ratio Portfolio ──")
    w_SR, S_max_formula = proposition_2_max_sharpe(Q_inv, mu, c, ones, r_f, rf_inv, k)
    mu_SR = return_risky(w_SR, mu)
    R_SR = risk_risky(w_SR, Q, c, k)
    S_SR_direct = sharpe_generalized(w_SR, mu, Q, c, k, r_f)
    budget_SR = check_budget(w_SR, label="w_SR")

    print(f"w_SR = {np.round(w_SR, 4)}  (paper: [-1.26, 1.17, -0.97, 2.05])")
    print(f"mu_P = {mu_SR:.4f}  (paper: 23.38)")
    print(f"R_P  = {R_SR:.4f}  (paper: 6.14)")
    print(f"Sharpe (direct)  = {S_SR_direct:.6f}")
    print(f"Sharpe (formula) = {S_max_formula:.6f}")
    print(f"|direct - formula| = {abs(S_SR_direct - S_max_formula):.2e}")
    print(f"Budget residual = {budget_SR:.2e}")

    results["w_SR"] = w_SR
    results["mu_SR"] = mu_SR
    results["R_SR"] = R_SR
    results["Sharpe_SR"] = S_SR_direct

    # ── Step 5 / Proposition 6: Tangency Portfolio ─────────────────────────────
    print("\n── Proposition 6: Tangency Portfolio ──")
    w_T = proposition_6_tangency(Q_inv, mu, c, ones, r_f, c_f)
    mu_T = return_risky(w_T, mu)
    R_T = risk_risky(w_T, Q, c, k)
    budget_T = check_budget(w_T, label="w_T")

    # Verify tangency lies on risky frontier
    R_T_risky_formula = proposition_4_risky_frontier_risk(mu_T, inv, k)
    # Verify tangency lies on rf frontier (w_f=0)
    R_T_rf_formula = proposition_5_rf_frontier_return(R_T, Q_inv, mu, c, ones, r_f, c_f, k)

    tangency_on_risky = abs(R_T - R_T_risky_formula)
    tangency_on_rf = abs(mu_T - R_T_rf_formula)

    print(f"w_T  = {np.round(w_T, 4)}  (paper: [-1.03, 1.32, -0.84, 1.55])")
    print(f"mu_P = {mu_T:.4f}  (paper: 18.63)")
    print(f"R_P  = {R_T:.4f}  (paper: 4.09)")
    print(f"Budget residual = {budget_T:.2e}")
    print(f"|R_T_direct - R_T_risky_formula| = {tangency_on_risky:.2e}")
    print(f"|mu_T_direct - mu_T_rf_formula|  = {tangency_on_rf:.2e}")

    # ── Key distinction: w_T ≠ w_SR ────────────────────────────────────────────
    wT_vs_wSR = np.linalg.norm(w_T - w_SR)
    print(f"\n||w_T - w_SR||_2 = {wT_vs_wSR:.6f}  (should be > 0)")
    assert wT_vs_wSR > 1e-6, "Tangency and MaxSharpe should differ!"
    print("✓ Tangency portfolio ≠ Maximum Sharpe Ratio portfolio (confirmed)")

    results["w_T"] = w_T
    results["mu_T"] = mu_T
    results["R_T"] = R_T

    # ── Step 6 / Proposition 8: Maximum Utility (no risk-free) ─────────────────
    print("\n── Proposition 8: Maximum Utility (Risky Only) ──")
    w_U, U_max_formula = proposition_8_max_utility(Q_inv, mu, c, ones, inv, k)
    mu_U = return_risky(w_U, mu)
    R_U = risk_risky(w_U, Q, c, k)
    U_direct = utility_risky(w_U, mu, Q, c, k)
    budget_U = check_budget(w_U, label="w_U")

    print(f"w_U  = {np.round(w_U, 4)}  (paper: [-1.70, 0.87, -1.21, 3.04])")
    print(f"mu_P = {mu_U:.4f}  (paper: 32.59)")
    print(f"R_P  = {R_U:.4f}  (paper: 13.28)")
    print(f"U (direct)  = {U_direct:.6f}")
    print(f"U (formula) = {U_max_formula:.6f}")
    print(f"|direct - formula| = {abs(U_direct - U_max_formula):.2e}")
    print(f"Budget residual = {budget_U:.2e}")

    results["w_U"] = w_U
    results["mu_U"] = mu_U
    results["R_U"] = R_U
    results["U_max"] = U_direct

    # ── Step 7 / Proposition 9: Maximum Utility (with risk-free) ───────────────
    print("\n── Proposition 9: Maximum Utility (With Risk-Free) ──")
    w_UF, w_f_UF, U_max_rf_formula = proposition_9_max_utility_rf(
        Q_inv, mu, c, ones, r_f, c_f, k
    )
    mu_UF = return_rf(w_UF, w_f_UF, mu, r_f)
    R_UF = risk_rf(w_UF, w_f_UF, Q, c, c_f, k)
    U_rf_direct = utility_rf(w_UF, w_f_UF, mu, Q, c, c_f, k, r_f)

    w_UF_full = np.append(w_UF, w_f_UF)
    print(f"w_UF (incl. rf) = {np.round(w_UF_full, 4)}")
    print(f"  Paper: [-0.67, 1.00, 0.00, 4.33, -3.67]  (last is w_f)")
    print(f"mu_P = {mu_UF:.4f}  (paper: 60.67)")
    print(f"R_P  = {R_UF:.4f}  (paper: 31.77)")
    print(f"U (direct)  = {U_rf_direct:.6f}")
    print(f"U (formula) = {U_max_rf_formula:.6f}")
    print(f"|direct - formula| = {abs(U_rf_direct - U_max_rf_formula):.2e}")

    results["w_UF"] = w_UF
    results["w_f_UF"] = w_f_UF
    results["mu_UF"] = mu_UF
    results["R_UF"] = R_UF

    # ── Step 8: Frontier equations and coefficients ─────────────────────────────
    print("\n── Risky-Only Frontier Coefficients ──")
    A_coef, B_coef, C_coef = risky_frontier_coefficients(inv, k)
    print(f"R_P = {A_coef:.4f} mu^2 + ({B_coef:.4f}) mu + {C_coef:.4f}")
    print(f"  Paper: R_P = 0.02 mu^2 - 0.60 mu + 6.68  (rounded to 2dp)")

    print("\n── Risk-Free Frontier ──")
    tilde_mu = mu - r_f * ones
    tilde_c = c - c_f * ones
    tilde_k = k + c_f
    p = float(tilde_mu @ Q_inv @ tilde_mu)
    q_val = float(tilde_c @ Q_inv @ tilde_c)
    s = float(tilde_mu @ Q_inv @ tilde_c)
    R_min_rf = rf_frontier_lower_bound(Q_inv, c, ones, c_f, k)

    # Paper: mu = sqrt(61.53 * (2*R_P - 2.00)) - 0.87
    # So coefficient inside sqrt = 2*p, and the - s = -0.87
    print(f"tilde_mu Q^{{-1}} tilde_mu^T (p) = {p:.4f}  (paper coeff: ~61.53/2={61.53/2:.2f})")
    print(f"tilde_mu Q^{{-1}} tilde_c^T (s) = {s:.4f}  (paper: -(-0.87) correction)")
    print(f"R_min,rf = {R_min_rf:.4f}  (paper: 1.00)")
    print(f"  Formula: mu = r_f + sqrt((2*R_P - 2*R_min_rf) * p) - s")
    print(f"         = {r_f} + sqrt({2*p:.2f}*(R_P - {R_min_rf:.2f})) - ({s:.4f})")

    results.update({
        "A_coef": A_coef, "B_coef": B_coef, "C_coef": C_coef,
        "p": p, "q_val": q_val, "s": s, "R_min_rf": R_min_rf,
    })

    # ── Step 9: Validate Proposition 3 across a return grid ────────────────────
    print("\n── Proposition 3: Direct vs Formula Risk Validation ──")
    mu_test_vals = [15.0, 20.0, 25.0, 30.0]
    for mu_test in mu_test_vals:
        w_test = proposition_3_min_risk_given_return(Q_inv, mu, c, ones, mu_test, inv)
        R_direct = risk_risky(w_test, Q, c, k)
        R_formula = proposition_4_risky_frontier_risk(mu_test, inv, k)
        residual = abs(R_direct - R_formula)
        print(f"  mu={mu_test:.1f}: R_direct={R_direct:.6f}, R_formula={R_formula:.6f}, |diff|={residual:.2e}")

    return results


def plot_frontiers(params: dict, inv, results: dict) -> None:
    """
    Generate frontier plots with sqrt(R_P) on x-axis.
    Saves to results/exp1_frontiers.png.
    """
    n, mu, Q, c, r_f, c_f, k = (
        params["n"], params["mu"], params["Q"], params["c"],
        params["r_f"], params["c_f"], params["k"],
    )
    ones = params["ones"]
    Q_inv = np.linalg.inv(Q)

    R_min = proposition_1_min_risk_formula(inv, k)
    R_min_rf = rf_frontier_lower_bound(Q_inv, c, ones, c_f, k)

    # Dense grids for frontiers
    mu_grid = np.linspace(proposition_1_min_return(inv), 75.0, 2000)
    R_risky = risky_frontier_grid(mu_grid, inv, k)

    # Filter to efficient (upper) branch only
    mu_Rmin = proposition_1_min_return(inv)
    mask_eff = mu_grid >= mu_Rmin

    R_rf_grid = np.linspace(max(R_min_rf, 0.0), 120.0, 2000)
    mu_rf_upper = rf_frontier_grid(R_rf_grid, Q_inv, mu, c, ones, r_f, c_f, k, "upper")
    mu_rf_lower = rf_frontier_grid(R_rf_grid, Q_inv, mu, c, ones, r_f, c_f, k, "lower")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: R_P on x-axis
    ax = axes[0]
    ax.plot(R_risky[mask_eff], mu_grid[mask_eff], "b-", lw=2, label="Risky frontier (efficient)")
    ax.plot(R_risky[~mask_eff], mu_grid[~mask_eff], "b--", lw=1, alpha=0.5, label="Risky frontier (inefficient)")
    valid_rf = ~np.isnan(mu_rf_upper)
    ax.plot(R_rf_grid[valid_rf], mu_rf_upper[valid_rf], "r-", lw=2, label="RF frontier (efficient)")
    ax.plot(R_rf_grid[~np.isnan(mu_rf_lower)], mu_rf_lower[~np.isnan(mu_rf_lower)],
            "r--", lw=1, alpha=0.5, label="RF frontier (inefficient)")

    portfolios = {
        "w_min": (results["R_min"], results["mu_min"], "go", "Min-Risk"),
        "w_SR": (results["R_SR"], results["mu_SR"], "b^", "Max-Sharpe"),
        "w_T": (results["R_T"], results["mu_T"], "rs", "Tangency"),
        "w_U": (results["R_U"], results["mu_U"], "m*", "Max-Util (no RF)"),
        "w_UF": (results["R_UF"], results["mu_UF"], "kD", "Max-Util (RF)"),
    }
    for key, (rp, mu_p, fmt, lbl) in portfolios.items():
        ax.plot(rp, mu_p, fmt, ms=10, label=lbl)

    ax.set_xlabel("Risk $R_P$", fontsize=12)
    ax.set_ylabel("Expected Return $\\mu_P$", fontsize=12)
    ax.set_title("Exp 1: Generalized Markowitz Frontiers\n(R_P axis)", fontsize=12)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlim(left=0)
    ax.grid(True, alpha=0.3)

    # Right: sqrt(R_P) on x-axis (as specified by methodology)
    ax2 = axes[1]
    ax2.plot(np.sqrt(R_risky[mask_eff]), mu_grid[mask_eff], "b-", lw=2, label="Risky (efficient)")
    ax2.plot(np.sqrt(R_risky[~mask_eff]), mu_grid[~mask_eff], "b--", lw=1, alpha=0.5, label="Risky (inefficient)")
    ax2.plot(np.sqrt(R_rf_grid[valid_rf]), mu_rf_upper[valid_rf], "r-", lw=2, label="RF (efficient)")
    valid_lower = ~np.isnan(mu_rf_lower)
    ax2.plot(np.sqrt(R_rf_grid[valid_lower]), mu_rf_lower[valid_lower],
             "r--", lw=1, alpha=0.5, label="RF (inefficient)")

    for key, (rp, mu_p, fmt, lbl) in portfolios.items():
        ax2.plot(np.sqrt(rp), mu_p, fmt, ms=10, label=lbl)

    ax2.set_xlabel("$\\sqrt{R_P}$", fontsize=12)
    ax2.set_ylabel("Expected Return $\\mu_P$", fontsize=12)
    ax2.set_title("Exp 1: Generalized Markowitz Frontiers\n($\\sqrt{R_P}$ axis)", fontsize=12)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.set_xlim(left=0)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "exp1_frontiers.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nFrontier plot saved to results/exp1_frontiers.png")


def save_results_table(results: dict, params: dict) -> pd.DataFrame:
    """
    Build and save the summary Table 1/2 analogues from the paper.
    """
    data = {
        "Portfolio": ["Min-Risk", "Max-Sharpe", "Tangency", "Max-Util (no RF)", "Max-Util (RF)"],
        "w1": [
            results["w_min"][0], results["w_SR"][0], results["w_T"][0],
            results["w_U"][0], results["w_UF"][0],
        ],
        "w2": [
            results["w_min"][1], results["w_SR"][1], results["w_T"][1],
            results["w_U"][1], results["w_UF"][1],
        ],
        "w3": [
            results["w_min"][2], results["w_SR"][2], results["w_T"][2],
            results["w_U"][2], results["w_UF"][2],
        ],
        "w4": [
            results["w_min"][3], results["w_SR"][3], results["w_T"][3],
            results["w_U"][3], results["w_UF"][3],
        ],
        "Expected Return": [
            results["mu_min"], results["mu_SR"], results["mu_T"],
            results["mu_U"], results["mu_UF"],
        ],
        "Risk": [
            results["R_min"], results["R_SR"], results["R_T"],
            results["R_U"], results["R_UF"],
        ],
    }
    df = pd.DataFrame(data).set_index("Portfolio")
    df = df.round(4)
    df.to_csv(RESULTS_DIR / "exp1_portfolio_table.csv")
    print("\n── Portfolio Summary Table ──")
    print(df.to_string())
    return df


if __name__ == "__main__":
    params = get_base_params()
    Q_inv = np.linalg.inv(params["Q"])
    inv = compute_risky_invariants(Q_inv, params["mu"], params["c"], params["ones"])

    results = run_experiment_1()
    plot_frontiers(params, inv, results)
    save_results_table(results, params)

    print("\n✓ Experiment 1 complete. Results saved to results/")
