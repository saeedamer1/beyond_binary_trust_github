# Beyond Binary Trust: Consistency-Based Weighting of Explicit Trust for Collaborative Filtering

Code, data and results for the paper

> **Beyond Binary Trust: Consistency-Based Weighting of Explicit Trust for Collaborative Filtering**
> *Scientific Reports* (under review).

The repository reproduces every table and figure of the paper. All results were obtained with a
fold-safe protocol: every quantity derived from ratings is computed from the training ratings of
each fold, and all hyperparameters are tuned on a separate validation split.

## Method in brief

Each explicit trust link u → v is weighted by the rating consistency of the trustee v:

```
RConsis(v) = (MAD_max − MAD(v)) / (MAD_max − MAD_min)
```

where MAD(v) is the mean absolute deviation of v's ratings from v's own mean. The weights enter a
biased matrix factorisation model at prediction time (Equation 13 of the paper):

```
r̂(u, j) = μ + b_u + b_j + δ · q_jᵀ p_u + (1 − δ) · q_jᵀ ( Σ_{e∈E(u)} w(u,e) p_e / Σ_{e∈E(u)} w(u,e) )
```

The general formula W(u, v) = α·PP(u, v) + (1 − α)·RConsis(v)^γ·RSpread(v)^(1−γ) is also
implemented, so that each component (rating spread, three popularity definitions) can be tested.
Validation selected α = 0, γ = 1, that is, W(u, v) = RConsis(v), on all three datasets.

## Repository structure

```
beyond_binary_trust/
├── run_all.py                  # reproduce everything from the command line
├── requirements.txt
├── data/                       # FilmTrust, Ciao, Epinions (ratings and trust links)
│   └── folds/                  # test fold (0 to 4) of every rating, written by src/export_folds.py
├── src/
│   ├── bbt_pipeline.py         # main pipeline: features, weights, models, tuning, evaluation
│   ├── soreg_faithful.py       # original SoReg (Ma et al., 2011), trained to convergence
│   ├── run_faithful.py         # runs the original SoReg on the same folds
│   ├── analyse.py              # summary tables by model and user group
│   ├── combine.py              # per-fold results and paired tests (t-test, Wilcoxon)
│   ├── extra_analyses.py       # validity of consistency, worked example, few-ratings check
│   ├── chen_zero_check.py      # share of zero Chen weights and co-rated items per link
│   ├── export_folds.py         # writes the fold assignments in data/folds/
│   ├── figures.py              # sensitivity sweeps (rc_sweeps.csv) and draft figures
│   ├── fig2_framework.py       # Figure 2 (framework and evaluation workflow)
│   ├── figures_method.py       # Figure 3 (binary versus weighted trust example)
│   └── fig2_drawio.py, fig3_drawio.py   # editable draw.io versions of Figures 2 and 3
├── notebooks/
│   ├── Reproduce_All.ipynb     # runs all experiments and compares with the reference run
│   └── Figure4_… to Figure7_…  # journal versions of Figures 4 to 7 (600 dpi, Times New Roman)
├── results/
│   └── reference/              # outputs of the reference run reported in the paper
└── figures/                    # final figures (PNG and PDF) and draw.io sources
```

## Installation

Python 3.10 or later.

```
pip install -r requirements.txt
```

## How to reproduce the results

Run everything from the command line:

```
python run_all.py --compare
```

or open `notebooks/Reproduce_All.ipynb` and run all cells. Your results are written to
`results/my_run/` and compared with `results/reference/`. For a quick check that the code runs,
use a single dataset:

```
python run_all.py --datasets filmtrust
```

Run time on a two-core machine is about 1 minute for FilmTrust, 5 minutes for Ciao and
15 to 20 minutes for Epinions, plus about 1.5 minutes for the summary tables and analyses. Small numerical differences between machines are expected, because
Numba compiles for the local CPU. Differences below 0.001 in MAE do not change any conclusion.

The figure notebooks in `notebooks/` contain the plotted values and run without the pipeline.
Each can also read the CSV files in `results/reference/` or in your own run.

## Experimental protocol

* Five-fold cross-validation over ratings (scikit-learn `KFold`, shuffle, seed 42). Each fold uses
  80% of the ratings for training and 20% for testing.
* Within each training part, 10% of the ratings form a validation split. All hyperparameters are
  selected on it, the model is refitted on the full training part, and the test part is used once.
* RConsis, RSpread, the popularity variants, min-max normalisation and expert selection are computed
  from the training ratings of each fold. The trust graph contains no ratings and is used in full.
* The number of trusted users K and the blending weight δ are tuned with binary weights and shared
  by all weighting variants, so that the weight is the only component that changes.
* Biased MF: d = 10, learning rate 0.009, regularisation 0.005, 20 epochs, SGD.
* Duplicate user–item ratings are removed at load time (the last one is kept), as are self-links
  and duplicate trust links.
* Significance: paired t-test over the five fold-level MAEs and Wilcoxon signed-rank test on
  per-rating absolute errors.

## Datasets

Statistics after removing duplicate ratings and self-links:

| Dataset   | Users with ratings | Items   | Ratings | Trust links | Rating scale |
|-----------|-------------------:|--------:|--------:|------------:|--------------|
| FilmTrust | 1,508              | 2,071   | 35,494  | 1,853       | 0.5 to 4.0   |
| Ciao      | 7,375              | 105,114 | 282,650 | 111,781     | 1 to 5       |
| Epinions  | 40,163             | 139,738 | 664,824 | 487,002     | 1 to 5       |

Files are tab-separated: `ratings_<dataset>.txt` has `user item rating`, and
`trust_<dataset>.txt` has `trustor trustee 1`. `data/folds/<dataset>_folds.csv` lists every rating
(after duplicate removal) with the fold in which it is used for testing.

Sources:
* FilmTrust: Guo et al. (2013), available from the FilmTrust project page.
* Ciao: Tang et al. (2012), mTrust, available from the MSU data page of the authors.
* Epinions: Richardson et al. (2003), available from the SNAP Stanford collection.

The datasets keep the licences of their original sources.

## Main results (MAE, mean over five folds)

| Method | FilmTrust | Ciao | Epinions |
|---|---:|---:|---:|
| User KNN | 0.6243 | 0.7662 | 0.8770 |
| PMF | 0.6404 | 0.8197 | 0.9042 |
| Biased MF | 0.6209 | 0.7261 | 0.8099 |
| SoRec | 0.6210 | 0.7211 | 0.8034 |
| SoReg, original (β tuned) | 0.6791 | 0.8575 | 0.9423 |
| SoReg with bias terms | **0.6155** | **0.7192** | **0.7975** |
| Top-10 experts, RConsis weights | 0.6208 | 0.7250 | 0.8083 |
| All trusted users, binary weights | 0.6188 | 0.7203 | 0.8000 |
| **All trusted users, RConsis weights (proposed)** | 0.6188 | 0.7202 | 0.7999 |

Standard deviations, all weighting variants and the paired tests are in
`results/reference/reference_summary.csv` and `results/reference/reference_tests.csv`.
As reported in the paper, consistency weighting improves on binary trust by a small but
consistent margin, while SoReg with bias terms remains the most accurate method.

### Model names in the result files

| Name | Model |
| --- | --- |
| `pmf`, `svd`, `knn` | PMF, biased MF, user KNN (Pearson) |
| `uniform` | Proposed model with binary trust (w = 1) |
| `rc` | Proposed model with RConsis weights (final method) |
| `uniform_top10`, `rc_top10` | Top-10 expert design, binary or RConsis weights |
| `rs`, `geo`, `arith` | RSpread alone; Reliability as geometric or arithmetic mean |
| `pp_indeg`, `pp_item`, `pp_freq` | Pair popularity with in-degree, item engagement or rating frequency |
| `full_indeg`, `full_item`, `full_freq` | Full formula with each popularity definition |
| `agree`, `etbrec`, `chen` | Agreement, ETBRec and Chen weights in Equation (13) |
| `sorec`, `soreg` | SoRec and SoReg with bias terms |
| `sorec_rc`, `soreg_rc` | SoRec and SoReg with RConsis weights |
| `soreg_faithful_paper`, `soreg_faithful_tuned` | Original SoReg with published or tuned β |

## Citation

```
@article{alameri_beyond_binary_trust,
  title   = {Beyond Binary Trust: Consistency-Based Weighting of Explicit Trust for Collaborative Filtering},
  author  = {Alameri, Saeed Amer and others},
  journal = {Scientific Reports},
  note    = {Under review}
}
```

## Licence

The code is released under the MIT Licence (see `LICENSE`). The datasets keep the licences of
their original sources.
