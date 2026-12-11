# Learning to rank industries on the NSE

Code for the paper *Learning to rank industries in an emerging market: relative risk-adjusted labels and sequence models for NSE industry rotation* (Gami and Jha, submitted to Knowledge and Information Systems).

The code starts from the labelled stock panel. Data collection, cleaning, feature construction and labelling are described in Sections 3 and 4 of the paper and Appendix A.

## Contents

| Folder / file | What it does | Paper |
| --- | --- | --- |
| `pipeline/PA05_v4_2_record_run.ipynb` | Record run: walk-forward training on the pinned calendar (anchor 15 Oct 2026), Model 1 (LightGBM), industry momentum, industry LSTM and its path-LightGBM twin; writes `Industry_Scores_E8_walkforward.parquet` | Sections 4, 5 |
| `evaluation/pa07_core.py` | Shared evaluation code: top-k portfolios, Newey-West t, rank IC, turnover, risk statistics | Section 5 |
| `evaluation/PA07_Paper_Tables.ipynb` | Builds Tables 1 to 6 | Section 6 |
| `evaluation/placebo_random.py` | Random-ranking placebo, 1,000 runs, seed 2026 | Table 7 |
| `evaluation/placebo_time_shift.py` | Time-shift placebo, 1,000 shifts of at least 252 sessions, seed 2026 | Table 7 |
| `evaluation/fig5_time_shift.py` | Figure 5 | Figure 5 |
| `evaluation/figures.py` | Figures 2 to 4 (needs the PA07 tables workbook) | Figures 2-4 |
| `evaluation/cost_sensitivity.py` | Results at round-trip costs from 0 to 1%, and break-even cost | Section 6.8 |
| `evaluation/portfolio_size.py` | Top-5, top-10 and top-20 portfolios | Section 6 |
| `evaluation/factor_regression.py` | Four-factor regressions on the IIMA Indian factors | Section 6.9, Table 8 |
| `evaluation/config.py` | File paths (override with environment variables) | |

## How to run

1. Install Python 3.10 or later and the packages in `requirements.txt`.
2. Put the input files in `data/` (see `data/README.md`).
3. Run `pipeline/PA05_v4_2_record_run.ipynb` (a GPU is recommended for the LSTM; it was run on Kaggle). Copy its `Industry_Scores_E8_walkforward.parquet` into `data/`.
4. In `evaluation/`, run `PA07_Paper_Tables.ipynb`, then any of the scripts, for example `python factor_regression.py`. Results are written to `evaluation/out/`.

The evaluation scripts need only the scores file and run on a laptop CPU in minutes. The LSTM results can differ slightly between GPUs; all other steps are deterministic with the fixed seeds.

## Citation

Gami, D. and Jha, A. K. (2026). Learning to rank industries in an emerging market: relative risk-adjusted labels and sequence models for NSE industry rotation. Submitted to *Knowledge and Information Systems*.

## Licence

MIT (see `LICENSE`).
