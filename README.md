# Generalized Markowitz Portfolio Theory — Deterministic Numerical Verification

## Overview

This repository contains a complete deterministic numerical replication of closed-form generalized Markowitz portfolio theory results. The generalized quadratic risk measure is defined as:

$$R_P(w) = \frac{1}{2} w Q w^T + c w^T + k$$

where `Q` is a symmetric positive definite matrix, `c` is a linear adjustment vector, and `k` is an additive constant.

## Experiments

| ID | Title |
|----|-------|
| Exp 1 | Deterministic Numerical Verification of Closed-Form Generalized Markowitz Results |
| Exp 2 | Sensitivity Analysis to Scaling the Linear Adjustment Vector via Lambda |
| Exp 3 | Sensitivity Analysis to Risk-Free Linear Adjustment c_f |
| Exp 4 | Sensitivity Analysis to Additive Risk Constant k |
| Exp 5 | Verification of the Generalized Mutual Fund Separation Theorem |

## Repository Structure

```
repo/
├── data/                    # Synthetic data generation (no empirical data required)
├── src/                     # Core implementation modules
│   ├── synthetic_data.py    # Base synthetic parameters
│   ├── risk_measures.py     # Generalized risk, return, Sharpe, utility functions
│   ├── scalar_invariants.py # Scalar invariant computations (a,b,c_mu,d,e,f,g)
│   ├── propositions.py      # All Propositions 1–9 closed-form portfolio objects
│   ├── frontier.py          # Risky-only and risk-free frontier computations
│   └── validation.py        # Numerical consistency validation
├── exp/                     # Experiment scripts
│   ├── exp1_base_verification.py
│   ├── exp2_lambda_sensitivity.py
│   ├── exp3_cf_sensitivity.py
│   ├── exp4_k_sensitivity.py
│   └── exp5_mutual_fund_separation.py
├── tests/                   # pytest tests
├── results/                 # Output artifacts (tables, plots, metrics)
│   └── RESULTS.md
└── README.md
```

## Usage

```bash
# Run all experiments
python exp/exp1_base_verification.py
python exp/exp2_lambda_sensitivity.py
python exp/exp3_cf_sensitivity.py
python exp/exp4_k_sensitivity.py
python exp/exp5_mutual_fund_separation.py

# Run tests
pytest tests/ -v
```

## Dependencies

- numpy, scipy, pandas, matplotlib, seaborn

No empirical market data is required. All experiments use purely synthetic static inputs.

## Key Synthetic Parameters

- **Assets**: n = 4 risky assets
- **Expected returns**: μ = (2, 5, 9, 14)
- **Risk matrix**: Q = [[6,2,-1,0],[2,5,1,1],[-1,1,4,1],[0,1,1,3]]
- **Linear adjustment**: c = (3,-4,2,-1)
- **Risk-free rate**: r_f = 1
- **Additive constant**: k = ½ c Q⁻¹ cᵀ + 1 ≈ 7.10
