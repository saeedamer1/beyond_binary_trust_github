# Beyond Binary Trust: A Weighted Approach to Enhance Trust-Based Collaborative Filtering Recommendations

This repository contains the code and data for the paper:

> **Beyond Binary Trust: A Weighted Approach to Enhance Trust-Based Collaborative Filtering Recommendations**  
> *Scientific Reports* (under review)

---

## Overview

Most trust-based recommender systems treat trust as binary — a user either trusts another or does not. This work proposes a weighted trust framework that enriches binary trust links with three behavioural signals derived from user rating history:

- **Rating Consistency (RC)** — how consistently a user rates items (via mean absolute deviation)
- **Rating Spread (RS)** — how broadly a user rates across the rating scale
- **User Popularity (PU)** — how many users follow a given user in the trust network

These signals are combined into a **Trust Weight** W(u,v) that replaces the uniform weight used in standard trust-based CF. An expert-vector blending approach then uses weighted trust neighbours to improve rating predictions via matrix factorisation.

---

## Repository Structure

```
beyond_binary_trust/
├── notebooks/
│   ├── Ablation_Study.ipynb           # V1–V4 ablation (5-fold CV)
│   ├── Joint_AlphaGamma_Search.ipynb  # 2D grid search over α and γ
│   └── Sensitivity_Analysis.ipynb     # One-at-a-time (OAT) sensitivity analysis
├── data/
│   ├── filmtrust/
│   │   ├── ratings_filmtrust.txt
│   │   └── trust_filmtrust.txt
│   ├── ciao/
│   │   ├── ratings_ciao.txt
│   │   └── trust_ciao.txt
│   └── epinions/
│       ├── ratings_epinions.txt
│       └── trust_epinions.txt
└── results/
    ├── ablation_results.csv           # V1–V4 MAE/RMSE for all datasets
    ├── joint_search_results.csv       # 25-point α×γ grid results
    ├── sensitivity_full_results.csv   # Full OAT sweep (60 rows)
    └── sensitivity_best_per_parameter.csv
```

---

## Datasets

| Dataset   | Users  | Items  | Ratings   | Trust links | Rating scale |
|-----------|--------|--------|-----------|-------------|--------------|
| FilmTrust | 1,508  | 2,071  | 35,497    | 1,853       | [0.5, 4.0]   |
| Ciao      | 7,375  | 99,746 | 284,086   | 111,781     | [1, 5]       |
| Epinions  | 40,163 | 139,738| 664,824   | 487,181     | [1, 5]       |

**Data format** — tab-separated text files, three columns:

- Ratings: `user_id  item_id  rating`
- Trust:   `trustor  trustee  1.0`  (trust is binary; the 1.0 column is the original binary value)

**Sources:**
- FilmTrust: Guo et al. (2013). *Leveraging user reviews to improve accuracy of movie recommendation.* Available from the FilmTrust project page.
- Ciao: Tang et al. (2012). *mTrust: Discerning multi-faceted trust in a connected world.* Available from the MSU SNAP group page.
- Epinions: Richardson et al. (2003). *Trust management for the semantic web.* Available from the SNAP Stanford network dataset collection.

---

## Notebooks

### 1. `Ablation_Study.ipynb`

Implements the full 5-fold cross-validation ablation comparing four model variants:

| Variant | Description |
|---------|-------------|
| V1: Uniform | All trusted neighbours have equal weight (w = 1) |
| V2: Reliability only | w = RC(v)^γ × RS(v)^(1−γ) |
| V3: Popularity only | w = PP(u,v) = β·PU(v) + (1−β)·PU(u) |
| V4: Full model | w = α·PP(u,v) + (1−α)·Reliability(v) |

Best parameters (from joint grid search):

| Dataset   | mf_α | α    | β    | γ    | n_experts |
|-----------|------|------|------|------|-----------|
| FilmTrust | 0.70 | 0.00 | 0.50 | 1.00 | 10        |
| Ciao      | 0.10 | 0.00 | 0.90 | 1.00 | 10        |
| Epinions  | 0.20 | 0.00 | 0.76 | 1.00 | 10        |

### 2. `Joint_AlphaGamma_Search.ipynb`

2D grid search over α ∈ {0, 0.25, 0.5, 0.75, 1} × γ ∈ {0, 0.25, 0.5, 0.75, 1} (25 combinations per dataset). Identifies the globally optimal (α, γ) pair for each dataset. Results are saved to `results/joint_search_results.csv`.

### 3. `Sensitivity_Analysis.ipynb`

One-at-a-time (OAT) sensitivity analysis. Each parameter (α, β, γ, n\_experts) is swept while holding all others fixed at their best values. Covers five values per parameter across all three datasets (60 experimental runs total). Results are saved to `results/sensitivity_full_results.csv`.

---

## Training Setup

All experiments use stochastic gradient descent (SGD) matrix factorisation with:

| Hyperparameter | Value |
|----------------|-------|
| Latent factors (d) | 10 |
| Learning rate (lr) | 0.009 |
| Regularisation (λ) | 0.005 |
| Epochs | 20 |
| Cross-validation | 5-fold |
| Train/test split | 80/20 |

---

## Requirements

```
pip install -r requirements.txt
```

Python 3.9 or later is recommended.

---

## How to Run

1. Clone the repository and install requirements.
2. Open any notebook under `notebooks/`.
3. Run all cells. Checkpoints are written to `results/` so long runs can be resumed if interrupted.

Each notebook is self-contained — it loads data, runs experiments, and saves results.

---

## Key Results

**Ablation study** — Overall MAE across datasets (lower is better):

| Dataset   | V1: Uniform | V2: Reliability | V3: Popularity | V4: Full |
|-----------|-------------|-----------------|----------------|----------|
| FilmTrust | 0.6164      | **0.6164**      | 0.6165         | **0.6164** |
| Ciao      | 0.7349      | **0.7349**      | 0.7349         | **0.7349** |
| Epinions  | 0.8111      | **0.8107**      | 0.8126         | **0.8107** |

The full results (including expert-user MAE/RMSE) are in `results/ablation_results.csv`.

---

## Citation

If you use this code or data in your work, please cite:

```
@article{saeed2025beyondbinary,
  title   = {Beyond Binary Trust: A Weighted Approach to Enhance Trust-Based Collaborative Filtering Recommendations},
  author  = {[Authors]},
  journal = {Scientific Reports},
  year    = {2025}
}
```

---

## License

The code in this repository is released under the MIT License. The datasets retain their original licenses from their respective sources.
