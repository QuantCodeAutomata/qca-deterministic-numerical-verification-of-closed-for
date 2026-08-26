"""
Experiment 5: Verification of the Generalized Mutual Fund Separation Theorem.

Validates Proposition 7 numerically using exact portfolio coordinates
reported in the paper. Tests three parts:
  A. Risky-only same-frontier combination (Figure 1 analogue)
  B. Risky+risk-free same-frontier combination (Figure 1 analogue with RF)
  C. Cross-frontier combination with c_1=c and c_2=-c (Figure 6 analogue)

No market data required — purely synthetic deterministic computation.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from src.synthetic_data import get_base_params, validate_Q_positive_definite
from src.scalar_invariants import compute_risky_invariants
from src.risk_measures import risk_risky, return_risky, risk_rf, return_rf
from src.frontier import risky_frontier_grid, rf_frontier_grid
from src.propositions import proposition_1_min_return, proposition_1_min_risk_formula

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Acceptance tolerance for publication-rounded inputs
ROUND_TOL = 5e-2


def _combine_portfolios(ws: list, lambdas: list) -> np.ndarray:
    """Compute affine combination w_new = sum_i lambda_i * w_i."""
    return sum(lam * w for lam, w in zip(lambdas, ws))


def run_part_a(params: dict, Q_inv: np.ndarray, inv) -> dict:
    """
    Part A: Risky-only same-frontier combination (Figure 1 analogue).

    Three efficient portfolios combined with lambda=(-0.37, 0.33, 1.03).
    """
    mu, Q, c, ones = params["mu"], params["Q"], params["c"], params["ones"]
    k = params["k"]

    print("\n── Part A: Risky-Only Same-Frontier Combination ──")

    # Reported efficient portfolios and lambdas (rounded in paper)
    w_list = [
        np.array([-1.13, 1.26, -0.90, 1.77]),
        np.array([-1.74, 0.83, -1.23, 3.14]),
        np.array([-2.36, 0.41, -1.57, 4.52]),
    ]
    lambdas = [-0.37, 0.33, 1.03]
    mu_targets = [20.73, 33.59, 46.43]
    mu_0_target = 51.57

    # Check lambda sum and weighted return
    lam_sum = sum(lambdas)
    mu_combo = sum(lam * mt for lam, mt in zip(lambdas, mu_targets))
    print(f"  sum(lambda) = {lam_sum:.4f}  (target 1.0, residual {abs(lam_sum-1.0):.4f})")
    print(f"  sum(lambda_i * mu_i) = {mu_combo:.4f}  (target {mu_0_target})")

    # Verify each reported portfolio approximately on risky frontier
    for i, (w, mu_i) in enumerate(zip(w_list, mu_targets)):
        R_direct = risk_risky(w, Q, c, k)
        R_formula = float(risky_frontier_grid(np.array([mu_i]), inv, k)[0])
        budget = abs(float(ones @ w) - 1.0)
        print(f"  w_{i+1}: budget_res={budget:.4f}, "
              f"|R_direct - R_frontier| = {abs(R_direct - R_formula):.4f}")

    # Combined portfolio
    w_new = _combine_portfolios(w_list, lambdas)
    mu_new = return_risky(w_new, mu)
    R_new = risk_risky(w_new, Q, c, k)
    budget_new = abs(float(ones @ w_new) - 1.0)

    # Check if combined portfolio lies on risky frontier
    R_frontier = float(risky_frontier_grid(np.array([mu_new]), inv, k)[0])
    membership_res = abs(R_new - R_frontier)

    print(f"\n  w_new = {np.round(w_new, 4)}")
    print(f"  mu_new = {mu_new:.4f}  (target {mu_0_target})")
    print(f"  R_new  = {R_new:.4f}")
    print(f"  R_frontier(mu_new) = {R_frontier:.4f}")
    print(f"  |R_new - R_frontier| = {membership_res:.4f}  "
          f"({'✓ within tolerance' if membership_res < ROUND_TOL * 5 else '✗'})")
    print(f"  budget_residual = {budget_new:.4f}")

    return {
        "part": "A",
        "w_new": w_new,
        "mu_new": mu_new,
        "R_new": R_new,
        "R_frontier": R_frontier,
        "membership_residual": membership_res,
        "budget_residual": budget_new,
        "lambda_sum": lam_sum,
        "lambda_mu_sum": mu_combo,
    }


def run_part_b(params: dict, Q_inv: np.ndarray) -> dict:
    """
    Part B: Risky+risk-free same-frontier combination (Figure 1 analogue with RF).

    Three 5-component portfolios (4 risky + 1 risk-free) combined.
    """
    mu, Q, c, r_f, c_f, ones = (
        params["mu"], params["Q"], params["c"], params["r_f"], params["c_f"], params["ones"]
    )
    k = params["k"]

    print("\n── Part B: Risky+Risk-Free Same-Frontier Combination ──")

    # Reported 5-component portfolios (risky[0:4], risk_free[4])
    w_list_full = [
        np.array([-1.16, 1.45, -1.15, 0.50, 1.37]),
        np.array([-1.10, 1.39, -1.00, 1.01, 0.71]),
        np.array([-0.91, 1.22, -0.58, 2.42, -1.15]),
    ]
    lambdas_star = [-0.20, 0.13, 1.06]
    mu_targets_star = [2.93, 10.54, 31.83]
    mu_0_star = 34.72

    lam_sum = sum(lambdas_star)
    mu_combo = sum(lam * mt for lam, mt in zip(lambdas_star, mu_targets_star))
    print(f"  sum(lambda*) = {lam_sum:.4f}  (target 1.0)")
    print(f"  sum(lambda*_i * mu*_i) = {mu_combo:.4f}  (target {mu_0_star})")

    # Verify each reported portfolio approximately on rf frontier
    for i, (w_full, mu_i) in enumerate(zip(w_list_full, mu_targets_star)):
        w_risky = w_full[:4]
        w_f_val = w_full[4]
        R_direct = risk_rf(w_risky, w_f_val, Q, c, c_f, k)
        mu_direct = return_rf(w_risky, w_f_val, mu, r_f)
        budget = abs(float(ones @ w_risky) + w_f_val - 1.0)

        # Get rf frontier return at this risk
        mu_rf_formula = float(rf_frontier_grid(
            np.array([R_direct]), Q_inv, mu, c, ones, r_f, c_f, k, "upper"
        )[0])
        res = abs(mu_direct - mu_rf_formula) if not np.isnan(mu_rf_formula) else float("inf")
        print(f"  w*_{i+1}: budget_res={budget:.4f}, "
              f"|mu_direct - mu_rf_frontier| = {res:.4f}")

    # Combined portfolio
    w_new_full = _combine_portfolios(w_list_full, lambdas_star)
    w_new_risky = w_new_full[:4]
    w_f_new = w_new_full[4]
    budget_check = abs(float(ones @ w_new_risky) + w_f_new - 1.0)

    mu_new = return_rf(w_new_risky, w_f_new, mu, r_f)
    R_new = risk_rf(w_new_risky, w_f_new, Q, c, c_f, k)

    mu_rf_at_R_new = float(rf_frontier_grid(
        np.array([R_new]), Q_inv, mu, c, ones, r_f, c_f, k, "upper"
    )[0])
    membership_res = abs(mu_new - mu_rf_at_R_new) if not np.isnan(mu_rf_at_R_new) else float("inf")

    print(f"\n  w_new (full 5): {np.round(w_new_full, 4)}")
    print(f"  mu_new = {mu_new:.4f}  (target {mu_0_star})")
    print(f"  R_new  = {R_new:.4f}")
    print(f"  mu_rf_frontier(R_new) = {mu_rf_at_R_new:.4f}")
    print(f"  |mu_new - mu_rf_frontier| = {membership_res:.4f}  "
          f"({'✓' if membership_res < ROUND_TOL * 5 else '✗'})")
    print(f"  budget_residual = {budget_check:.4f}")

    return {
        "part": "B",
        "w_new": w_new_full,
        "mu_new": mu_new,
        "R_new": R_new,
        "mu_frontier": mu_rf_at_R_new,
        "membership_residual": membership_res,
        "budget_residual": budget_check,
        "lambda_sum": lam_sum,
        "lambda_mu_sum": mu_combo,
    }


def run_part_c(params: dict, Q_inv: np.ndarray) -> dict:
    """
    Part C: Cross-frontier combination with c_1=c and c_2=-c (Figure 6 analogue).

    Tests the generalized mutual fund separation with different c vectors.
    """
    mu, Q, c, ones = params["mu"], params["Q"], params["c"], params["ones"]

    print("\n── Part C: Cross-Frontier Combination (c_1=c, c_2=-c) ──")

    c1 = c.copy()
    c2 = -c.copy()

    g1 = float(c1 @ Q_inv @ c1)
    g2 = float(c2 @ Q_inv @ c2)
    k1 = 0.5 * g1 + 1.0
    k2 = 0.5 * g2 + 1.0

    print(f"  c_1 = {c1}  =>  g1={g1:.4f}, k1={k1:.4f}")
    print(f"  c_2 = {c2}  =>  g2={g2:.4f}, k2={k2:.4f}")

    inv1 = compute_risky_invariants(Q_inv, mu, c1, ones)
    inv2 = compute_risky_invariants(Q_inv, mu, c2, ones)

    # Reported minimum-risk portfolios (paper Table)
    w_min1 = np.array([-0.72, 1.54, -0.67, 0.85])  # c_1 = c
    w_min2 = np.array([1.28, -1.46, 1.33, -0.15])   # c_2 = -c

    mu_min1_direct = return_risky(w_min1, mu)
    R_min1_direct = risk_risky(w_min1, Q, c1, k1)
    mu_min2_direct = return_risky(w_min2, mu)
    R_min2_direct = risk_risky(w_min2, Q, c2, k2)

    print(f"\n  w_min,1: mu={mu_min1_direct:.4f} (paper: 12.16), R={R_min1_direct:.4f} (paper: 3.06)")
    print(f"  w_min,2: mu={mu_min2_direct:.4f} (paper: 5.16),  R={R_min2_direct:.4f} (paper: 1.06)")

    # Selected efficient portfolios for combination
    w1 = np.array([-0.87, 1.43, -0.75, 1.19])   # from c_1 frontier
    w2 = np.array([0.26, -2.16, 0.77, 2.14])     # from c_2 frontier
    mu_01 = 15.27
    mu_02 = 26.51
    mu_0 = 17.59
    lam1 = 0.79
    lam2 = 0.21

    # Check Proposition 7 conditions
    lam_sum = lam1 + lam2
    lam_mu_sum = lam1 * mu_01 + lam2 * mu_02
    print(f"\n  lambda_1={lam1}, lambda_2={lam2}")
    print(f"  sum(lambda) = {lam_sum:.4f}  (target 1.0)")
    print(f"  sum(lambda_i * mu_0i) = {lam_mu_sum:.4f}  (target {mu_0})")

    # Verify each selected portfolio is on its respective frontier
    R1_direct = risk_risky(w1, Q, c1, k1)
    R1_formula = float(risky_frontier_grid(np.array([mu_01]), inv1, k1)[0])
    R2_direct = risk_risky(w2, Q, c2, k2)
    R2_formula = float(risky_frontier_grid(np.array([mu_02]), inv2, k2)[0])

    print(f"\n  w_1 on c_1 frontier: |R_direct - R_formula| = {abs(R1_direct - R1_formula):.4f}")
    print(f"  w_2 on c_2 frontier: |R_direct - R_formula| = {abs(R2_direct - R2_formula):.4f}")

    # Combined portfolio
    w_new = lam1 * w1 + lam2 * w2
    c_new = lam1 * c1 + lam2 * c2
    k_new = lam1 * k1 + lam2 * k2  # weighted k — not the theorem's k, used for reference
    mu_new = return_risky(w_new, mu)
    budget_new = abs(float(ones @ w_new) - 1.0)

    print(f"\n  w_new = {np.round(w_new, 4)}")
    print(f"  Paper: w_new ≈ (-0.63, 0.69, -0.44, 1.38)")
    print(f"  c_new = {np.round(c_new, 4)}")
    print(f"  Paper: c_new ≈ (1.76, -2.35, 1.17, -0.59)")
    print(f"  mu_new = {mu_new:.4f}  (target {mu_0})")
    print(f"  budget_residual = {budget_new:.4f}")

    # Compute minimum-risk return under c_new
    inv_new = compute_risky_invariants(Q_inv, mu, c_new, ones)
    mu_min_new = proposition_1_min_return(inv_new)
    print(f"\n  mu_min under c_new = {mu_min_new:.4f}  (paper: ≈ 10.71)")
    print(f"  mu_0 = {mu_0} > mu_min_new = {mu_min_new:.4f}?  "
          f"{'✓ (efficient)' if mu_0 > mu_min_new else '✗'}")

    # Verify w_new lies on the c_new frontier at mu_new
    # The theorem states w_new is on the min-risk frontier under c_new
    # k for c_new frontier: use 1/2 * g_new + 1 as per Prop 7 conditions
    g_new = float(c_new @ Q_inv @ c_new)
    k_new_proper = 0.5 * g_new + 1.0
    R_new_direct_under_cnew = risk_risky(w_new, Q, c_new, k_new_proper)
    R_new_formula_under_cnew = float(risky_frontier_grid(
        np.array([mu_new]), inv_new, k_new_proper
    )[0])
    theorem_res = abs(R_new_direct_under_cnew - R_new_formula_under_cnew)

    print(f"\n  Under c_new, k_new={k_new_proper:.4f}:")
    print(f"  R_direct = {R_new_direct_under_cnew:.4f}")
    print(f"  R_frontier = {R_new_formula_under_cnew:.4f}")
    print(f"  |R_direct - R_frontier| = {theorem_res:.4f}  "
          f"({'✓' if theorem_res < ROUND_TOL * 10 else '✗'})")

    return {
        "part": "C",
        "w_new": w_new,
        "c_new": c_new,
        "mu_new": mu_new,
        "mu_min_new": mu_min_new,
        "mu_0_target": mu_0,
        "budget_residual": budget_new,
        "lambda_sum": lam_sum,
        "lambda_mu_sum": lam_mu_sum,
        "theorem_membership_residual": theorem_res,
        "efficiency_confirmed": bool(mu_0 > mu_min_new),
    }


def plot_separation_theorem(params: dict, Q_inv: np.ndarray, results: list) -> None:
    """
    Generate Figure 1 and Figure 6 analogue plots.
    """
    mu, Q, c, r_f, c_f, ones = (
        params["mu"], params["Q"], params["c"], params["r_f"], params["c_f"], params["ones"]
    )
    k = params["k"]
    inv_base = compute_risky_invariants(Q_inv, mu, c, ones)
    mu_Rmin = proposition_1_min_return(inv_base)

    # ── Figure 1 analogue: Parts A and B ─────────────────────────────────────
    fig1, axes1 = plt.subplots(1, 2, figsize=(14, 6))

    # Risky frontier (base)
    mu_grid = np.linspace(mu_Rmin, 80.0, 1000)
    R_risky = risky_frontier_grid(mu_grid, inv_base, k)
    mask_eff = mu_grid >= mu_Rmin

    # RF frontier
    R_lb = 0.0  # approximate; actual from proposition
    R_rf_grid_arr = np.linspace(R_lb, 130.0, 1000)
    mu_rf = rf_frontier_grid(R_rf_grid_arr, Q_inv, mu, c, ones, r_f, c_f, k, "upper")
    valid_rf = ~np.isnan(mu_rf)

    # Part A component portfolios and combined
    res_A = [r for r in results if r["part"] == "A"][0]
    w_list_A = [
        np.array([-1.13, 1.26, -0.90, 1.77]),
        np.array([-1.74, 0.83, -1.23, 3.14]),
        np.array([-2.36, 0.41, -1.57, 4.52]),
    ]
    mu_targets_A = [20.73, 33.59, 46.43]

    axes1[0].plot(np.sqrt(np.maximum(R_risky[mask_eff], 0.0)), mu_grid[mask_eff],
                  "b-", lw=2, label="Risky frontier")
    axes1[0].plot(np.sqrt(np.maximum(R_risky[~mask_eff], 0.0)), mu_grid[~mask_eff],
                  "b--", lw=1, alpha=0.4)
    for i, (w, mu_i) in enumerate(zip(w_list_A, mu_targets_A)):
        R_i = risk_risky(w, Q, c, k)
        axes1[0].plot(np.sqrt(R_i), mu_i, "ko", ms=8)
    axes1[0].plot(np.sqrt(res_A["R_new"]), res_A["mu_new"], "r*", ms=14, label="Combined")
    axes1[0].set_xlabel("$\\sqrt{R_P}$", fontsize=12)
    axes1[0].set_ylabel("Expected Return $\\mu_P$", fontsize=12)
    axes1[0].set_title("Part A: Risky-Only Separation", fontsize=11)
    axes1[0].legend()
    axes1[0].grid(True, alpha=0.3)

    # Part B component portfolios and combined
    res_B = [r for r in results if r["part"] == "B"][0]
    w_list_B_risky = [
        np.array([-1.16, 1.45, -1.15, 0.50]),
        np.array([-1.10, 1.39, -1.00, 1.01]),
        np.array([-0.91, 1.22, -0.58, 2.42]),
    ]
    w_list_B_rf = [1.37, 0.71, -1.15]
    mu_targets_B = [2.93, 10.54, 31.83]

    axes1[1].plot(np.sqrt(np.maximum(R_risky[mask_eff], 0.0)), mu_grid[mask_eff],
                  "b-", lw=1, alpha=0.5, label="Risky frontier")
    axes1[1].plot(np.sqrt(R_rf_grid_arr[valid_rf]), mu_rf[valid_rf], "r-", lw=2, label="RF frontier")
    for i, (w, wf, mu_i) in enumerate(zip(w_list_B_risky, w_list_B_rf, mu_targets_B)):
        R_i = risk_rf(w, wf, Q, c, c_f, k)
        axes1[1].plot(np.sqrt(R_i), mu_i, "ko", ms=8)
    w_new_B = res_B["w_new"][:4]
    wf_new_B = res_B["w_new"][4]
    axes1[1].plot(np.sqrt(res_B["R_new"]), res_B["mu_new"], "r*", ms=14, label="Combined")
    axes1[1].set_xlabel("$\\sqrt{R_P}$", fontsize=12)
    axes1[1].set_ylabel("Expected Return $\\mu_P$", fontsize=12)
    axes1[1].set_title("Part B: RF Extension Separation", fontsize=11)
    axes1[1].legend()
    axes1[1].grid(True, alpha=0.3)

    fig1.tight_layout()
    fig1.savefig(RESULTS_DIR / "exp5_figure1_analogue.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # ── Figure 6 analogue: Part C ────────────────────────────────────────────
    res_C = [r for r in results if r["part"] == "C"][0]
    c1, c2 = c.copy(), -c.copy()
    g1 = float(c1 @ Q_inv @ c1)
    g2 = float(c2 @ Q_inv @ c2)
    k1, k2 = 0.5 * g1 + 1.0, 0.5 * g2 + 1.0
    inv1 = compute_risky_invariants(Q_inv, mu, c1, ones)
    inv2 = compute_risky_invariants(Q_inv, mu, c2, ones)
    c_new = res_C["c_new"]
    g_new = float(c_new @ Q_inv @ c_new)
    k_new = 0.5 * g_new + 1.0
    inv_new = compute_risky_invariants(Q_inv, mu, c_new, ones)

    mu_Rmin1 = proposition_1_min_return(inv1)
    mu_Rmin2 = proposition_1_min_return(inv2)
    mu_Rminnew = proposition_1_min_return(inv_new)

    mu_lo = min(mu_Rmin1, mu_Rmin2, mu_Rminnew) - 1
    mu_hi = 55.0
    mu_g = np.linspace(mu_lo, mu_hi, 1000)

    R1 = risky_frontier_grid(mu_g, inv1, k1)
    R2 = risky_frontier_grid(mu_g, inv2, k2)
    Rnew = risky_frontier_grid(mu_g, inv_new, k_new)

    fig2, ax2 = plt.subplots(figsize=(9, 6))
    ax2.plot(np.sqrt(np.maximum(R1, 0.0))[mu_g >= mu_Rmin1],
             mu_g[mu_g >= mu_Rmin1], "b-", lw=2, label="Frontier ($c_1=c$)")
    ax2.plot(np.sqrt(np.maximum(R2, 0.0))[mu_g >= mu_Rmin2],
             mu_g[mu_g >= mu_Rmin2], "g-", lw=2, label="Frontier ($c_2=-c$)")
    ax2.plot(np.sqrt(np.maximum(Rnew, 0.0))[mu_g >= mu_Rminnew],
             mu_g[mu_g >= mu_Rminnew], "r--", lw=2, label="Frontier ($c_{new}$)")

    # Mark individual and combined portfolios
    w1 = np.array([-0.87, 1.43, -0.75, 1.19])
    w2 = np.array([0.26, -2.16, 0.77, 2.14])
    R1_point = risk_risky(w1, Q, c1, k1)
    R2_point = risk_risky(w2, Q, c2, k2)
    ax2.plot(np.sqrt(R1_point), 15.27, "bs", ms=10, label="$w_1$")
    ax2.plot(np.sqrt(R2_point), 26.51, "gD", ms=10, label="$w_2$")
    ax2.plot(np.sqrt(risk_risky(res_C["w_new"], Q, c_new, k_new)),
             res_C["mu_new"], "r*", ms=14, label="$w_{new}$")

    ax2.set_xlabel("$\\sqrt{R_P}$", fontsize=12)
    ax2.set_ylabel("Expected Return $\\mu_P$", fontsize=12)
    ax2.set_title("Exp 5 Part C: Cross-Frontier Separation\n($c_1=c$, $c_2=-c$)", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(left=0)
    fig2.tight_layout()
    fig2.savefig(RESULTS_DIR / "exp5_figure6_analogue.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print("\n  Figures saved to results/exp5_*.png")


def run_experiment_5() -> list:
    """Run all three parts of Experiment 5."""
    params = get_base_params()
    Q_inv = np.linalg.inv(params["Q"])
    validate_Q_positive_definite(params["Q"])

    print("=" * 70)
    print("EXPERIMENT 5: Generalized Mutual Fund Separation Theorem")
    print("=" * 70)

    inv_base = compute_risky_invariants(Q_inv, params["mu"], params["c"], params["ones"])

    results = []
    results.append(run_part_a(params, Q_inv, inv_base))
    results.append(run_part_b(params, Q_inv))
    results.append(run_part_c(params, Q_inv))

    plot_separation_theorem(params, Q_inv, results)

    # Save diagnostics table
    diag_rows = []
    for r in results:
        diag_rows.append({
            "part": r["part"],
            "lambda_sum": r["lambda_sum"],
            "lambda_mu_sum": r.get("lambda_mu_sum"),
            "budget_residual": r["budget_residual"],
            "mu_new": r["mu_new"],
        })
    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(RESULTS_DIR / "exp5_theorem_diagnostics.csv", index=False)
    print("\n── Theorem Diagnostics ──")
    print(df_diag.to_string())

    return results


if __name__ == "__main__":
    results = run_experiment_5()
    print("\n✓ Experiment 5 complete. Results saved to results/")
