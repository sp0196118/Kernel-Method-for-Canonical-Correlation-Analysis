# IE506: A Kernel Method for Canonical Correlation Analysis (KCCA)

**Course:** IE 506 — Machine Learning: Principles and Techniques (Jan–May 2023)  
**Team:** The Learners — 22N0452, 22N0465  
**Institution:** Indian Institute of Technology Bombay  

---

## Overview

This project proposes and implements a **Kernel method for Canonical Correlation Analysis (KCCA)** that extends standard linear CCA to nonlinear feature spaces using kernel functions.

Standard CCA finds linear projections of two multivariate sets that maximize their cross-correlation. When the underlying relationship is nonlinear, linear CCA falls short. KCCA addresses this by first mapping both sets into a reproducing kernel Hilbert space (RKHS), where the correlation is maximized via a generalized eigenvalue problem — without explicitly computing the high-dimensional feature map (the "kernel trick").

---

## Method Summary

### Linear CCA

For multivariate sets x ∈ ℝⁿˣ and y ∈ ℝⁿʸ, find projections **a**, **b** such that:

```
ρ = E[uv] / sqrt(Var(u) · Var(v))    is maximized
```

where u = ⟨a, x⟩ and v = ⟨b, y⟩.

### Kernel CCA

Map x → φₓ(x) ∈ Hₓ and y → φᵧ(y) ∈ Hᵧ. The regularized Lagrangian becomes:

```
L = E[(u−Eu)(v−Ev)] − (λ₁/2)E[(u−Eu)²] − (λ₂/2)E[(v−Ev)²] + (η/2)(|a|² + |b|²)
```

This reduces to the **generalized eigenvalue problem**:

```
Mβ = λLα,    Mᵀα = λNβ
```

where:
- `M = (1/N) KₓJKᵧ`
- `L = (1/N) KₓJKₓ + η₁Kₓ`
- `N = (1/N) KᵧJKᵧ + η₂Kᵧ`
- `J = I − (1/N)11ᵀ` (centering matrix)
- Kₓ, Kᵧ are kernel (Gram) matrices

The solution α, β are the KCCA projection coefficients.

### Kernels Compared

| Kernel    | Formula                              |
|-----------|--------------------------------------|
| Gaussian (RBF) | exp(−‖x₁−x₂‖² / 2σ²)         |
| Linear    | xᵀy                                  |
| Polynomial| (xᵀy + c)ᵈ                          |
| Sigmoid   | tanh(κxᵀy + θ)                      |
| Laplacian | exp(−‖x₁−x₂‖ / σ)                  |

---

## Repository Structure

```
IE506-Kernel-CCA/
├── notebooks/
│   └── The_Learners_IE506_Demo.ipynb   # Full implementation: CCA, KCCA, kernel comparison
├── src/
│   └── kcca.py                          # Standalone KCCA module (reusable functions)
├── data/
│   └── README_data.md                   # Dataset descriptions and download links
├── results/
│   └── results_summary.md               # Key findings from experiments
├── docs/
│   └── IE506_KCCA_Report.pdf            # Full project report
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Datasets

| Dataset | Type | Shape | Source |
|---------|------|-------|--------|
| Employee Performance (CCA Data) | Linear | 1000 × 9 | [S3 link](https://articledatas3.s3.eu-central-1.amazonaws.com/canonicalcorrelationanalysisdata.csv) |
| Uber Stock Prediction | Non-linear | 725 × 7 | Kaggle |

The employee dataset has input features `{PsychTest1, PsychTest2, YrsEdu, IQ, HrsTrn, HrsWrk}` and output features `{ClientSat, SuperSat, ProjCompl}`.

---

## Key Results

- **Linear data:** CCA and KCCA both perform well; CCA's `u1` accounts for most variation in `v1` (correlation ≈ 0.999).
- **Non-linear data (Uber):** KCCA with Gaussian kernel achieves near-perfect correlation (0.9999) vs. CCA's 0.608 — a substantial improvement.
- **Best kernel:** Gaussian (RBF) and Laplacian kernels outperform polynomial and sigmoid on the tested datasets.
- **Feature contribution:** The analysis of α and β coefficients reveals which input/output features dominate each canonical variate.

---

## Setup & Usage

```bash
pip install -r requirements.txt
jupyter notebook notebooks/The_Learners_IE506_Demo.ipynb
```

To use the standalone module:

```python
from src.kcca import KernelCCA

model = KernelCCA(kernel='gaussian', sigma=1.0, eta=1.0, n_components=2)
model.fit(X_train, Y_train)
U, V = model.transform(X_test, Y_test)
```

---

## References

1. B. Schölkopf, A. Smola, K. Müller. *Kernel Principal Component Analysis.* Advances in Kernel Methods, MIT Press, 1998.
2. H. Asoh, O. Takechi. *An Approximation of Non-linear Canonical Correlation Analysis by Multilayer Perceptrons.* ICANN, 1994.
3. Employee Performance Dataset — [S3 link](https://articledatas3.s3.eu-central-1.amazonaws.com/canonicalcorrelationanalysisdata.csv)
4. Uber Stock Dataset — [Kaggle](https://www.kaggle.com)

---

## License

Academic project for IE506, IIT Bombay. Not intended for commercial use.
