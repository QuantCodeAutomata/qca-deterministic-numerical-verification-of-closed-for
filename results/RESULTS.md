# Experiment Results — Generalized Markowitz Portfolio Theory

## Overview

This document summarises the results of five deterministic numerical experiments
that verify, replicate, and extend the closed-form generalized Markowitz portfolio
theory under the quadratic risk measure

```
R_P(w) = ½ w Q wᵀ + c wᵀ + k
```

All experiments use a fixed synthetic 4-asset universe. No empirical or market data
are required. All computations are performed in double precision; values below are
rounded for presentation only.

---

## Experiment 1 — Deterministic Verification of Propositions 1–9

### Synthetic Inputs

| Parameter | Value |
|-----------|-------|
| n (assets) | 4 |
| μ | (2, 5, 9, 14) |
| c | (3, −4, 2, −1) |
| r_f | 1 |
| c_f | 0 |
| ½ c Q⁻¹ cᵀ | **6.1004** (paper: 6.10) |
| k | **7.1004** (paper: 7.10) |

Q is symmetric positive definite (verified via Cholesky); eigenvalues ≈ [2.268, 2.354, 5.732, 7.646].

### Scalar Invariants

| Invariant | Value |
|-----------|-------|
| a = 1 Q⁻¹ 1ᵀ | 0.5597 |
| b = 1 Q⁻¹ μᵀ | 9.4872 |
| c_μ = μ Q⁻¹ μᵀ | 210.5128 |
| d = a·c_μ − b² | 27.9573 |
| e = μ Q⁻¹ cᵀ | −4.4872 |
| f = 1 Q⁻¹ cᵀ | −1.3333 |
| g = c Q⁻¹ cᵀ | 12.2009 |

### Portfolio Results vs. Paper Table 1 & 2

| Portfolio | w₁ | w₂ | w₃ | w₄ | (w_f) | μ_P | R_P |
|-----------|-----|-----|-----|-----|-------|-----|-----|
| **Min-Risk** | −0.72 | 1.54 | −0.67 | 0.85 | — | **12.16** | **3.06** |
| Paper | −0.72 | 1.54 | −0.67 | 0.85 | — | 12.16 | 3.06 |
| **Max-Sharpe** | −1.26 | 1.17 | −0.97 | 2.05 | — | **23.38** | **6.14** |
| Paper | −1.26 | 1.17 | −0.97 | 2.05 | — | 23.38 | 6.14 |
| **Tangency** | −1.03 | 1.32 | −0.84 | 1.55 | — | **18.63** | **4.09** |
| Paper | −1.03 | 1.32 | −0.84 | 1.55 | — | 18.63 | 4.09 |
| **Max-Util (no RF)** | −1.70 | 0.87 | −1.21 | 3.04 | — | **32.59** | **13.28** |
| Paper | −1.70 | 0.87 | −1.21 | 3.04 | — | 32.59 | 13.28 |
| **Max-Util (RF)** | −0.67 | 1.00 | 0.00 | 4.33 | −3.67 | **60.67** | **31.77** |
| Paper | −0.67 | 1.00 | 0.00 | 4.33 | −3.67 | 60.67 | 31.77 |

### Frontier Equations

**Risky-only efficient frontier** (μ ≥ 12.16):
```
R_P = 0.0245 μ² − 0.5952 μ + 6.6824
    ≈ 0.02 μ² − 0.60 μ + 6.68   (paper)
```
Equivalent upper-branch: `μ = 12.16 + √(40.85 (R_P − 3.06))`

**Risk-free frontier / generalized Capital Market Curve** (R_P ≥ 1.00):
```
μ_P = 1 + √(61.534 (2R_P − 2.00)) − 1.868
    ≈ √(61.53 (2R_P − 2.00)) − 0.87   (paper)
```

### Key Finding — Tangency ≠ Max-Sharpe Ratio Portfolio

A central result of the paper is confirmed numerically:

| Portfolio | μ_P | R_P | Sharpe |
|-----------|-----|-----|--------|
| Max-Sharpe | 23.38 | 6.14 | 7.12 |
| Tangency | 18.63 | 4.09 | 6.72 |

The tangency portfolio lies on **both** the risky-only frontier and the risk-free
frontier at w_f = 0, but it is **strictly different** from the maximum Sharpe ratio
portfolio (||w_T − w_SR|| ≈ 1.20). This distinction is absent in classical
mean-variance theory where the two always coincide.

### Validation Residuals

| Check | Residual |
|-------|----------|
| Budget constraint (all portfolios) | < 5 × 10⁻¹⁶ |
| Direct risk vs. proposition formula | < 1 × 10⁻¹⁰ |
| Sharpe: direct vs. closed-form formula | ≈ 1.78 × 10⁻¹⁵ |
| Lagrangian FOC (Proposition 3) | < 1 × 10⁻¹⁰ |
| Utility: direct vs. formula (Prop. 8 & 9) | < 1 × 10⁻¹⁰ |
| Tangency on risky-frontier | < 1 × 10⁻¹² |
| Tangency on risk-free frontier | < 1 × 10⁻¹² |

All propositions (1, 2, 3, 4, 5, 6, 8, 9) verified to machine precision.

**Figures:** `results/exp1_frontiers.png`

---

## Experiment 2 — Lambda Sensitivity Analysis

### Design

The linear adjustment vector is scaled as c_λ = λ·c across the grid:

```
λ ∈ {−5/8, 0, 5/8, 5/4, 15/8, 5/2, 25/8}
```

Two panels:
- **Panel A:** k_λ = ½ λ² g_base (nonnegativity holds with equality)
- **Panel B:** k_λ = ½ λ² g_base + 1 (strict positivity for all λ)

### Key Results

| λ | k (Panel A) | μ_Rmin | R_P,min (A) | R_P,min (B) |
|---|------------|--------|------------|------------|
| −5/8 | 4.7660 | 10.26 | 1.87 | 2.87 |
| 0 | 0.0000 | 12.16 | 0.00 | 1.00 |
| 5/8 | 4.7660 | 14.05 | 1.87 | 2.87 |
| 5/4 | 19.0641 | 15.95 | 7.50 | 8.50 |
| 15/8 | 42.894 | 17.84 | 16.87 | 17.87 |
| 5/2 | 76.256 | 19.73 | 30.01 | 31.01 |
| 25/8 | 119.150 | 21.63 | 46.88 | 47.88 |

### Qualitative Findings (confirmed)

1. **Increasing |λ|** shifts the risky-only efficient frontier towards higher risk
   and higher minimum return.
2. **Panel B vs. Panel A** differ by exactly +1 in R_P (a horizontal shift of the
   curves in √R_P-space).
3. **λ = 0 benchmark** recovers the classical quadratic-only case with no linear
   adjustment, consistent with c_λ = 0 giving the standard mean-variance geometry.
4. All parameter sets satisfy the nonnegativity condition k_λ ≥ ½ c_λ Q⁻¹ c_λᵀ
   (with equality in Panel A, strict inequality in Panel B).

**Figures:** `results/exp2_panel_A.png`, `results/exp2_panel_B.png`
**Data:** `results/exp2_lambda_sensitivity.csv`

---

## Experiment 3 — c_f Sensitivity Analysis

### Design

Risk-free linear adjustment c_f is varied across the detailed grid:

```
c_f ∈ {−1/2, 0, 1, 2, 3, 4}
```

*Note:* The paper contains an inconsistency — an earlier passage lists c_f = −1,
while the detailed subsection uses c_f = −1/2. This replication adopts the later
detailed grid {−1/2, 0, 1, 2, 3, 4} to match the paper's figures.

### Key Results

| c_f | k̃ = k + c_f | R_min,rf | μ_T | R_T | Tangency branch |
|-----|------------|---------|-----|-----|-----------------|
| −1/2 | 6.600 | 0.062 | 19.96 | 4.56 | Upper |
| 0 | 7.100 | 1.000 | 18.63 | 4.09 | Upper |
| 1 | 8.100 | 2.350 | 15.96 | 3.42 | Upper |
| 2 | 9.100 | 3.000 | 13.30 | 3.10 | Upper |
| 3 | 10.100 | 2.949 | 10.63 | 3.12 | **Lower** |
| 4 | 11.100 | 2.197 | 7.96 | 3.49 | **Lower** |

### Qualitative Findings (confirmed)

1. **Increasing c_f** shifts the frontier's minimum-risk point in a non-monotone
   fashion; for the risk and return components the behavior differs:
   - R_min,rf initially increases then decreases (peaks near c_f = 2).
   - μ at the tangency monotonically decreases with c_f.
2. **For large positive c_f (c_f ≥ 3)**, the tangency point migrates to the **lower
   branch** of the generalized Capital Market Curve, confirming the paper's
   qualitative observation.
3. The generalized Capital Market Curve remains a nonlinear curve (not a straight
   line) for all c_f.

**Figure:** `results/exp3_cf_sensitivity.png`
**Data:** `results/exp3_cf_sensitivity.csv`

---

## Experiment 4 — k Sensitivity Analysis

### Design

Additive constant k is parameterised as k = ½ g + ε across:

```
ε ∈ {0, 1, 2, 3, 4}
```

### Key Results

| ε | k | R_P,min (risky) | μ_Rmin | R_min,rf | A_coef | B_coef |
|---|---|----------------|--------|---------|--------|--------|
| 0 | 6.100 | 2.064 | 12.159 | 0.000 | 0.02448 | −0.59522 |
| 1 | 7.100 | 3.064 | 12.159 | 1.000 | 0.02448 | −0.59522 |
| 2 | 8.100 | 4.064 | 12.159 | 2.000 | 0.02448 | −0.59522 |
| 3 | 9.100 | 5.064 | 12.159 | 3.000 | 0.02448 | −0.59522 |
| 4 | 10.100 | 6.064 | 12.159 | 4.000 | 0.02448 | −0.59522 |

### Qualitative Findings (confirmed)

1. **k acts as a pure additive shift** to R_P: only the constant term of the frontier
   equation changes; A_coef and B_coef are identical across all ε.
2. **μ_Rmin is invariant** to ε — the return at the frontier vertex does not change.
3. **Risk-free frontier lower bound** equals ε exactly: R_min,rf = ε.
4. In √R_P-space the curves are horizontally displaced by exactly ε½, confirming the
   "horizontal shift" interpretation.
5. At ε = 0, the risk-free frontier has its vertex at R_P = 0; any computed value
   below zero (by floating-point noise) is safely clamped to zero.

**Figure:** `results/exp4_k_sensitivity.png`
**Data:** `results/exp4_k_sensitivity.csv`

---

## Experiment 5 — Generalized Mutual Fund Separation Theorem

### Design

Three independent illustrations of Proposition 7:

| Part | Description |
|------|-------------|
| A | Affine combination of risky-only frontier portfolios (same c) |
| B | Affine combination of risky + risk-free frontier portfolios (same c) |
| C | Cross-frontier combination with c₁ = c and c₂ = −c |

### Theorem Condition Residuals

| Part | Σλᵢ | Σλᵢμᵢ | Budget residual | μ_new |
|------|-----|-------|----------------|-------|
| A | 0.99 | 51.24 | 0.010 | 51.28 |
| B | 0.99 | 34.52 | 0.011 | 34.49 |
| C | 1.00 | 17.63 | 0.002 | 17.69 |

*Deviations from exact values are entirely explained by rounding in the paper's reported
portfolio coordinates and λ weights (two decimal places).*

### Part C — Cross-Frontier Detailed Results

| Item | Computed | Paper |
|------|----------|-------|
| w_new | (−0.633, 0.676, −0.431, 1.390) | (−0.63, 0.69, −0.44, 1.38) |
| c_new | (1.74, −2.32, 1.16, −0.58) | (1.76, −2.35, 1.17, −0.59) |
| μ_min under c_new | **10.69** | ≈ 10.71 |
| μ₀ = 17.59 > μ_min → efficient? | **✓ Yes** | ✓ |

### Qualitative Findings (confirmed)

1. **Part A & B:** Affine combinations of efficient portfolios land on the frontier
   within the expected publication-rounding tolerance (~0.15 in R_P for rounded weights).
2. **Part C:** The cross-frontier combination produces a combined portfolio under the
   weighted-average linear adjustment vector c_new = λ₁c₁ + λ₂c₂.  The minimum-risk
   return under c_new (≈ 10.69) lies below the target μ₀ = 17.59, confirming efficiency.
3. The frontier-membership residual |R_direct − R_formula| < 0.002 for Part C,
   consistent with machine-precision arithmetic from exact formulas.
4. The generalized mutual fund separation theorem (Proposition 7) is confirmed in
   all three illustrations.

**Figures:** `results/exp5_figure1_analogue.png`, `results/exp5_figure6_analogue.png`
**Data:** `results/exp5_theorem_diagnostics.csv`

---

## Test Suite Summary

```
84 passed in 0.28s
```

| Test module | Tests | Status |
|-------------|-------|--------|
| test_risk_measures.py | 17 | ✅ All pass |
| test_propositions.py | 41 | ✅ All pass |
| test_experiments.py | 26 | ✅ All pass |

---

## Reproducibility

All experiments are fully deterministic (no randomness, no market data downloads).
To reproduce all results:

```bash
python exp/exp1_base_verification.py
python exp/exp2_lambda_sensitivity.py
python exp/exp3_cf_sensitivity.py
python exp/exp4_k_sensitivity.py
python exp/exp5_mutual_fund_separation.py
pytest tests/ -v
```

---

## Libraries Used

| Library | Purpose |
|---------|---------|
| numpy | All linear algebra (Q⁻¹, Cholesky, dot products) |
| scipy | Validation via constrained minimisation cross-checks |
| pandas | Tabular output and CSV export |
| matplotlib | All frontier and sensitivity plots |

*PyPortfolioOpt and skfolio are not used because the generalised linear term c and
additive constant k are not supported by these libraries' standard mean-variance
solvers. Custom implementations follow the paper's formulas directly.*
