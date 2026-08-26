"""
Experiment 3: Sensitivity Analysis to Risk-Free Linear Adjustment c_f
in the Generalized Capital Market Curve.

Studies how varying c_f shifts the frontier with a risk-free asset,
including its minimum-risk point and tangency structure.

Note: The paper has an inconsistency — an early list mentions c_f=-1
while the later detailed subsection uses c_f=-1/2. The later detailed
grid {-1/2, 0, 1, 2, 3, 4} is used here for figure replication.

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
import warnings

from src.synthetic_data import get_base_params, validate_Q_positive_definite
from src.scalar_invariants import compute_risky_invariants
from src.frontier import risky_frontier_grid, rf_frontier_grid, rf_frontier_lower_bound
from src.propositions import (
    proposition_1_min_return, proposition_1_min_risk_formula,
    proposition_6_tangency,
)
from src.risk_measures import risk_risky, return_risky

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Detailed grid from paper's later subsection (used for figure replication)
CF_GRID = [-0.5, 0.0, 1.0, 2.0, 3.0, 4.0]
CF_LABELS = ["-1/2", "0", "1", "2", "3", "4"]


def run_experiment_3() -> pd.DataFrame:
    """
    Execute Experiment 3: c_f sensitivity analysis.
    Returns tidy DataFrame with one row per c_f value.
    """
    params = get_base_params()
    mu, Q, c, r_f = params["mu"], params["Q"], params["c"], params["r_f"]
    ones = params["ones"]
    Q_inv = np.linalg.inv(Q)
    k = params["k"]

    validate_Q_positive_definite(Q)

    print("=" * 70)
    print("EXPERIMENT 3: c_f Sensitivity Analysis")
    print("=" * 70)
    print("Note: Paper has inconsistency (early set uses c_f=-1, later uses c_f=-1/2).")
    print("Using later detailed grid: {-1/2, 0, 1, 2, 3, 4}")
    print(f"Fixed: r_f={r_f}, k={k:.6f}")

    # Also compute base risky frontier for reference
    inv_base = compute_risky_invariants(Q_inv, mu, c, ones)
    mu_Rmin_base = proposition_1_min_return(inv_base)
    R_Pmin_base = proposition_1_min_risk_formula(inv_base, k)
    mu_grid_base = np.linspace(mu_Rmin_base, 80.0, 1000)
    R_risky_base = risky_frontier_grid(mu_grid_base, inv_base, k)

    colors = cm.viridis(np.linspace(0.1, 0.9, len(CF_GRID)))
    rows = []

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Overlay base risky frontier for context
    mask_base = mu_grid_base >= mu_Rmin_base
    axes[0].plot(
        np.sqrt(np.maximum(R_risky_base[mask_base], 0.0)),
        mu_grid_base[mask_base],
        "k--", lw=1.5, alpha=0.5, label="Risky frontier (base c)"
    )
    axes[1].plot(
        np.sqrt(np.maximum(R_risky_base[mask_base], 0.0)),
        mu_grid_base[mask_base],
        "k--", lw=1.5, alpha=0.5, label="Risky frontier (base c)"
    )

    for c_f, label, col in zip(CF_GRID, CF_LABELS, colors):
        tilde_c = c - c_f * ones
        tilde_k = k + c_f
        tilde_mu = mu - r_f * ones

        p = float(tilde_mu @ Q_inv @ tilde_mu)
        q = float(tilde_c @ Q_inv @ tilde_c)
        s = float(tilde_mu @ Q_inv @ tilde_c)

        # Minimum-risk point of the risk-free frontier
        R_min_rf = tilde_k - 0.5 * q
        # Domain: R_P >= R_min_rf

        # Compute tangency portfolio
        tange_ok = True
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                w_T = proposition_6_tangency(Q_inv, mu, c, ones, r_f, c_f)
                tangency_warned = len(caught) > 0
            mu_T = return_risky(w_T, mu)
            R_T = risk_risky(w_T, Q, c, k)
            budget_T = abs(float(ones @ w_T) - 1.0)
        except ValueError as exc:
            tange_ok = False
            mu_T, R_T, budget_T = None, None, None
            tangency_warned = False
            print(f"  c_f={label}: Tangency ill-posed: {exc}")

        # Verify tangency on rf frontier
        if tange_ok and R_T is not None:
            # mu_T should equal rf_frontier_return at R_T with w_f=0
            try:
                mu_T_rf = float(rf_frontier_grid(
                    np.array([R_T]), Q_inv, mu, c, ones, r_f, c_f, k, "upper"
                )[0])
                tangency_res = abs(mu_T - mu_T_rf) if not np.isnan(mu_T_rf) else float("inf")
            except Exception:
                tangency_res = float("inf")

            # Also check lower branch
            try:
                mu_T_lower = float(rf_frontier_grid(
                    np.array([R_T]), Q_inv, mu, c, ones, r_f, c_f, k, "lower"
                )[0])
                lower_res = abs(mu_T - mu_T_lower) if not np.isnan(mu_T_lower) else float("inf")
            except Exception:
                lower_res = float("inf")

            on_upper = tangency_res < 1e-6
            on_lower = lower_res < 1e-6
        else:
            tangency_res, lower_res, on_upper, on_lower = None, None, False, False

        rows.append({
            "c_f": c_f,
            "label": label,
            "tilde_k": tilde_k,
            "p": p,
            "q": q,
            "s": s,
            "R_min_rf": R_min_rf,
            "tangency_ok": tange_ok,
            "mu_T": mu_T,
            "R_T": R_T,
            "tangency_on_upper": on_upper,
            "tangency_on_lower": on_lower,
            "tangency_res_upper": tangency_res,
            "tangency_res_lower": lower_res,
        })

        print(
            f"  c_f={label:>4s}: tilde_k={tilde_k:.4f}, R_min_rf={R_min_rf:.4f}, "
            f"mu_T={f'{mu_T:.2f}' if mu_T is not None else 'N/A':>7s}, "
            f"on_upper={on_upper}, on_lower={on_lower}"
        )

        # Plot risk-free frontier
        R_lb = max(R_min_rf, 0.0)
        R_rf_grid_arr = np.linspace(R_lb, 130.0, 1000)
        mu_rf_upper = rf_frontier_grid(R_rf_grid_arr, Q_inv, mu, c, ones, r_f, c_f, k, "upper")
        mu_rf_lower = rf_frontier_grid(R_rf_grid_arr, Q_inv, mu, c, ones, r_f, c_f, k, "lower")

        valid_u = ~np.isnan(mu_rf_upper)
        valid_l = ~np.isnan(mu_rf_lower)

        axes[0].plot(
            np.sqrt(R_rf_grid_arr[valid_u]), mu_rf_upper[valid_u],
            color=col, lw=2, label=f"$c_f$={label}"
        )
        axes[1].plot(
            np.sqrt(R_rf_grid_arr[valid_u]), mu_rf_upper[valid_u],
            color=col, lw=2, label=f"$c_f$={label} (eff)"
        )
        axes[1].plot(
            np.sqrt(R_rf_grid_arr[valid_l]), mu_rf_lower[valid_l],
            color=col, lw=1, alpha=0.4, ls="--"
        )

        if tange_ok and R_T is not None:
            axes[0].plot(np.sqrt(R_T), mu_T, "o", color=col, ms=8)
            axes[1].plot(np.sqrt(R_T), mu_T, "o", color=col, ms=8)

    for ax, title in zip(axes, [
        "RF Frontier by $c_f$ (efficient branch)",
        "RF Frontier by $c_f$ (both branches)"
    ]):
        ax.set_xlabel("$\\sqrt{R_P}$", fontsize=12)
        ax.set_ylabel("Expected Return $\\mu_P$", fontsize=12)
        ax.set_title(f"Exp 3: {title}", fontsize=11)
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=0)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp3_cf_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  Figure saved to results/exp3_cf_sensitivity.png")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp3_cf_sensitivity.csv", index=False)

    print("\n── c_f Sensitivity Summary ──")
    print(df[["label", "tilde_k", "R_min_rf", "mu_T", "R_T", "tangency_on_upper", "tangency_on_lower"]].to_string())

    # Check monotonicity of R_min_rf with c_f
    r_min_vals = df["R_min_rf"].values
    diffs = np.diff(r_min_vals)
    print(f"\nR_min_rf differences (Δ across c_f grid): {np.round(diffs, 4)}")
    mostly_increasing = np.sum(diffs > 0) > len(diffs) // 2
    print(f"Mostly increasing in c_f: {mostly_increasing}")

    return df


if __name__ == "__main__":
    df = run_experiment_3()
    print("\n✓ Experiment 3 complete. Results saved to results/")
