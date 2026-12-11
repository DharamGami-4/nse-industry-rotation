# Data

The input files are not included in this repository. They are built from National Stock Exchange of India data and are available from the corresponding author on reasonable request.

| File | Used by | What it is |
| --- | --- | --- |
| `Master_Data_Labeled_Multi_Target.parquet` | `pipeline/PA05_v4_2_record_run.ipynb` | Daily stock panel with the 47 features and the labels (stock-day level) |
| `NSE_Index_Daily.parquet` | `pipeline/PA05_v4_2_record_run.ipynb` | Daily NIFTY 50 and NIFTY 500 closes |
| `Industry_Scores_E8_walkforward.parquet` | `evaluation/*` | Output of the record run: every industry's scores and forward returns on each test day |
| `FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv` | `evaluation/factor_regression.py` | Indian four-factor returns, free from the IIMA data library (link below) |

Indian four factors: Agarwalla, S. K., Jacob, J. and Varma, J. R. (2013), Four factor model in Indian equities market, W.P. No. 2013-09-05, IIM Ahmedabad. https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/ (Daily file, survivorship-bias adjusted).

Place the files in this folder, or point to them with the environment variables `SCORES_FILE` and `FACTORS_FILE` (see `evaluation/config.py`).
