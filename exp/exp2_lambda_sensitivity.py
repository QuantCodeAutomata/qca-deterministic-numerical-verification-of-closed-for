"""
Experiment 2: Sensitivity Analysis to Scaling the Linear Adjustment Vector via Lambda.

Studies how scaling c by lambda affects risky-only and risk-free frontiers
under two k specifications (Panel A and Panel B).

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
from src.frontier import risky_frontier_grid, rf_frontier_grid, rf_frontier_lower_bound
from src.propositions import proposition_1_min_return, proposition_1_min_risk_formula

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Exact lambda grid from the paper
LAMBDA_GRID = [-5/8, 0, 5/8, 5/4, 15/8, 5/2, 25/8]
LAMBDA_LABELS = ["-5/8", "0", "5/8", "5/4", "15/8", "5/2", "25/8"]


def run_experiment_2() -> pd.DataFrame:
    """
    Execute Experiment 2: lambda-sensitivity for two k specifications.
    Returns tidy DataFrame with one row per (lambda, panel).
    """
    params = get_base_params()
    mu, Q, c, r_f, c_f = params["mu"], params["Q"], params["c"], params["r_f"], params["c_f"]
    ones = params["ones"]
    Q_inv = np.linalg.inv(Q)

    validate_Q_positive_definite(Q)

    g_base = float(c @ Q_inv @ c)  # base g = c Q^{-1} c^T

    print("=" * 70)
    print("EXPERIMENT 2: Lambda Sensitivity Analysis")
    print("=" * 70)
    print(f"g_base = {g_base:.6f},  lambda grid: {LAMBDA_LABELS}")

    rows = []
    fig_panel_A, axes_A = plt.subplots(1, 2, figsize=(14, 6))
    fig_panel_B, axes_B = plt.subplots(1, 2, figsize=(14, 6))
    colors = cm.plasma(np.linspace(0.1, 0.9, len(LAMBDA_GRID)))

    for panel_idx, (panel_name, k_offset) in enumerate([("A", 0.0), ("B", 1.0)]):
        fig = fig_panel_A if panel_name == "A" else fig_panel_B
        axes = axes_A if panel_name == "A" else axes_B

        print(f"\n── Panel {panel_name} (k = 1/2 * lambda^2 * g_base + {k_offset:.0f}) ──")

        for lam_idx, (lam, lam_label) in enumerate(zip(LAMBDA_GRID, LAMBDA_LABELS)):
            c_lam = lam * c
            g_lam = float(c_lam @ Q_inv @ c_lam)  # lambda^2 * g_base
            k_lam = 0.5 * g_lam + k_offset

            # Verify nonnegativity k >= g_lam / 2
            nonneg_ok = k_lam >= 0.5 * g_lam - 1e-12
            sharpe_strict = k_lam > 0.5 * g_lam + 1e-12

            # Compute invariants for this (lambda, c_lam)
            inv = compute_risky_invariants(Q_inv, mu, c_lam, ones)

            mu_Rmin = proposition_1_min_return(inv)
            R_Pmin = proposition_1_min_risk_formula(inv, k_lam)
            R_min_rf = rf_frontier_lower_bound(Q_inv, c_lam, ones, c_f, k_lam)

            # Risky frontier grid
            mu_grid = np.linspace(mu_Rmin, mu_Rmin + 70, 1000)
            R_risky = risky_frontier_grid(mu_grid, inv, k_lam)
            mask_eff = mu_grid >= mu_Rmin

            # Risk-free frontier grid
            R_rf_lb = max(R_min_rf, 0.0)
            R_rf_grid = np.linspace(R_rf_lb, 130.0, 1000)
            mu_rf = rf_frontier_grid(R_rf_grid, Q_inv, mu, c_lam, ones, r_f, c_f, k_lam, "upper")

            # Summary diagnostics
            mu_at_R15 = None
            if R_Pmin <= 15.0:
                # return at R_P=15
                R_check = np.array([15.0])
                mu_at_15 = rf_frontier_grid(R_check, Q_inv, mu, c_lam, ones, r_f, c_f, k_lam, "upper")
                mu_at_R15 = float(mu_at_15[0]) if not np.isnan(mu_at_15[0]) else None

            rows.append({
                "lambda": lam,
                "lambda_label": lam_label,
                "panel": panel_name,
                "k": k_lam,
                "g_lambda": g_lam,
                "nonneg_ok": nonneg_ok,
                "sharpe_strict": sharpe_strict,
                "mu_Rmin": mu_Rmin,
                "R_Pmin": R_Pmin,
                "R_min_rf": R_min_rf,
                "mu_at_RP15": mu_at_R15,
            })

            print(
                f"  lambda={lam_label:>5s}: k={k_lam:.4f}, mu_Rmin={mu_Rmin:.2f}, "
                f"R_Pmin={R_Pmin:.4f}, R_min_rf={R_min_rf:.4f}, "
                f"strict_sharpe={sharpe_strict}"
            )

            col = colors[lam_idx]

            # Plot risky frontier (sqrt(R_P) on x-axis)
            sqrt_R_risky = np.sqrt(np.maximum(R_risky, 0.0))
            axes[0].plot(sqrt_R_risky[mask_eff], mu_grid[mask_eff],
                         color=col, lw=2, label=f"λ={lam_label}")

            # Plot rf frontier
            valid = ~np.isnan(mu_rf)
            if np.any(valid):
                axes[1].plot(np.sqrt(R_rf_grid[valid]), mu_rf[valid],
                             color=col, lw=2, label=f"λ={lam_label}")

        for ax, title_suffix in zip(axes, ["Risky-Only Frontier", "Risk-Free Frontier"]):
            ax.set_xlabel("$\\sqrt{R_P}$", fontsize=12)
            ax.set_ylabel("Expected Return $\\mu_P$", fontsize=12)
            ax.set_title(f"Panel {panel_name}: {title_suffix}\n(λ sensitivity)", fontsize=11)
            ax.legend(fontsize=8, ncol=2)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(left=0)

        fig.tight_layout()
        fname = RESULTS_DIR / f"exp2_panel_{panel_name}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\n  Panel {panel_name} figure saved to results/exp2_panel_{panel_name}.png")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp2_lambda_sensitivity.csv", index=False)
    print("\n── Lambda Sensitivity Summary ──")
    print(df[["lambda_label", "panel", "k", "mu_Rmin", "R_Pmin", "R_min_rf"]].to_string())
    return df


if __name__ == "__main__":
    df = run_experiment_2()
    print("\n✓ Experiment 2 complete. Results saved to results/")
