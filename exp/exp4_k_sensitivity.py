"""
Experiment 4: Sensitivity Analysis to Additive Risk Constant k.

Studies how changing k (as k = 1/2 * g + epsilon) shifts the risky-only
and risk-free frontiers horizontally in sqrt(R_P) space.

No market data required — purely synthetic deterministic computation.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path

from src.synthetic_data import get_base_params, validate_Q_positive_definite
from src.scalar_invariants import compute_risky_invariants
from src.frontier import (
    risky_frontier_coefficients, risky_frontier_grid,
    rf_frontier_grid, rf_frontier_lower_bound,
)
from src.propositions import proposition_1_min_return, proposition_1_min_risk_formula

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Epsilon grid from the paper: k = 1/2 * g + epsilon
EPSILON_GRID = [0, 1, 2, 3, 4]


def run_experiment_4() -> pd.DataFrame:
    """
    Execute Experiment 4: k (epsilon) sensitivity analysis.
    Returns tidy DataFrame with one row per epsilon.
    """
    params = get_base_params()
    mu, Q, c, r_f, c_f = params["mu"], params["Q"], params["c"], params["r_f"], params["c_f"]
    ones = params["ones"]
    Q_inv = np.linalg.inv(Q)
    g_base = params["g"]

    validate_Q_positive_definite(Q)

    # Compute invariants (same for all epsilon — only k changes)
    inv = compute_risky_invariants(Q_inv, mu, c, ones)
    mu_Rmin = proposition_1_min_return(inv)  # same for all epsilon
    A_coef, B_coef, _ = risky_frontier_coefficients(inv, 0.0)  # constant-free coefficients

    print("=" * 70)
    print("EXPERIMENT 4: Additive Risk Constant k Sensitivity")
    print("=" * 70)
    print(f"g = c Q^{{-1}} c^T = {g_base:.6f}")
    print(f"Epsilon grid: {EPSILON_GRID}")
    print(f"mu_Rmin (fixed) = {mu_Rmin:.6f}  (same for all epsilon)")
    print(f"Frontier shape coefficients: A={A_coef:.6f}, B={B_coef:.6f}  (same for all epsilon)")
    print("Only C_coef = (constant term) + k changes with epsilon.\n")

    colors = cm.cool(np.linspace(0.1, 0.9, len(EPSILON_GRID)))
    rows = []

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Common mu and R grids for consistent comparison
    mu_grid_full = np.linspace(mu_Rmin - 5, mu_Rmin + 70, 2000)

    for eps, col in zip(EPSILON_GRID, colors):
        k = 0.5 * g_base + eps

        # Verify nonnegativity
        assert k >= 0.5 * g_base - 1e-12, f"Nonnegativity violated at eps={eps}"

        R_Pmin = proposition_1_min_risk_formula(inv, k)
        A_c, B_c, C_c = risky_frontier_coefficients(inv, k)

        # Verify only C_coef changes with epsilon
        assert abs(A_c - A_coef) < 1e-12, "A_coef should be constant in epsilon"
        assert abs(B_c - B_coef) < 1e-12, "B_coef should be constant in epsilon"

        # Risky frontier
        R_risky = risky_frontier_grid(mu_grid_full, inv, k)
        mask_eff = mu_grid_full >= mu_Rmin

        # Risk-free frontier: lower bound = epsilon (since c_f=0)
        R_min_rf = rf_frontier_lower_bound(Q_inv, c, ones, c_f, k)  # should equal eps
        assert abs(R_min_rf - eps) < 1e-10, f"R_min_rf should equal eps={eps}"

        R_lb = max(R_min_rf, 0.0)
        R_rf_grid_arr = np.linspace(R_lb, 130.0, 2000)
        mu_rf_upper = rf_frontier_grid(R_rf_grid_arr, Q_inv, mu, c, ones, r_f, c_f, k, "upper")
        mu_rf_lower = rf_frontier_grid(R_rf_grid_arr, Q_inv, mu, c, ones, r_f, c_f, k, "lower")

        # Sample returns at fixed risk values for cross-section comparison
        test_R_vals = [10.0, 20.0, 30.0]
        mu_at_test = {}
        for R_test in test_R_vals:
            if R_test >= R_Pmin:
                test_mu = float(risky_frontier_grid(
                    np.array([mu_Rmin + 1.0]),  # use upper branch formula
                    inv, k
                )[0])
                # Use direct frontier return at fixed R for risky: invert formula
                # R = A*mu^2 + B*mu + C  =>  mu = (-B + sqrt(B^2 - 4A(C-R))) / (2A)
                disc = B_c**2 - 4.0 * A_c * (C_c - R_test)
                if disc >= 0:
                    mu_upper = (-B_c + np.sqrt(disc)) / (2.0 * A_c)
                    mu_at_test[f"mu_risky_at_R{R_test:.0f}"] = mu_upper
                else:
                    mu_at_test[f"mu_risky_at_R{R_test:.0f}"] = None
            else:
                mu_at_test[f"mu_risky_at_R{R_test:.0f}"] = None

        rows.append({
            "epsilon": eps,
            "k": k,
            "R_Pmin_risky": R_Pmin,
            "mu_Rmin": mu_Rmin,
            "R_min_rf": R_min_rf,
            "A_coef": A_c,
            "B_coef": B_c,
            "C_coef": C_c,
            **mu_at_test,
        })

        print(
            f"  eps={eps}: k={k:.4f}, R_Pmin={R_Pmin:.4f}, "
            f"R_min_rf={R_min_rf:.4f}, C_coef={C_c:.4f}"
        )

        label = f"ε={eps}"

        # Plot risky frontier with sqrt(R_P) on x-axis
        R_plot = np.maximum(R_risky, 0.0)
        axes[0].plot(np.sqrt(R_plot[mask_eff]), mu_grid_full[mask_eff],
                     color=col, lw=2, label=label)

        # Plot rf frontier
        valid_u = ~np.isnan(mu_rf_upper)
        valid_l = ~np.isnan(mu_rf_lower)
        axes[1].plot(np.sqrt(R_rf_grid_arr[valid_u]), mu_rf_upper[valid_u],
                     color=col, lw=2, label=f"{label} (eff)")
        axes[1].plot(np.sqrt(R_rf_grid_arr[valid_l]), mu_rf_lower[valid_l],
                     color=col, lw=1, alpha=0.4, ls="--")

    for ax, title in zip(axes, [
        "Risky-Only Frontier (ε shifts C_coef only)",
        "Risk-Free Frontier (ε shifts lower bound)",
    ]):
        ax.set_xlabel("$\\sqrt{R_P}$", fontsize=12)
        ax.set_ylabel("Expected Return $\\mu_P$", fontsize=12)
        ax.set_title(f"Exp 4: {title}", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=0)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp4_k_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  Figure saved to results/exp4_k_sensitivity.png")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp4_k_sensitivity.csv", index=False)

    print("\n── k Sensitivity Summary ──")
    print(df[["epsilon", "k", "R_Pmin_risky", "mu_Rmin", "R_min_rf", "C_coef"]].to_string())

    # Verify A_coef and B_coef constant across all epsilon
    assert df["A_coef"].std() < 1e-12, "A_coef should be constant!"
    assert df["B_coef"].std() < 1e-12, "B_coef should be constant!"
    print("\n✓ A_coef and B_coef are invariant to epsilon (k only shifts C_coef)")

    # Verify R_min_rf equals epsilon
    residuals = (df["R_min_rf"] - df["epsilon"]).abs()
    print(f"✓ max |R_min_rf - epsilon| = {residuals.max():.2e}  (should be < 1e-10)")

    return df


if __name__ == "__main__":
    df = run_experiment_4()
    print("\n✓ Experiment 4 complete. Results saved to results/")
