"""Paths used by the evaluation scripts. Override with environment variables if your files live elsewhere."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
SCORES_FILE = os.environ.get('SCORES_FILE', os.path.join(HERE, '..', 'data', 'Industry_Scores_E8_walkforward.parquet'))
FACTORS_FILE = os.environ.get('FACTORS_FILE', os.path.join(HERE, '..', 'data', 'FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv'))
TABLES_FILE = os.environ.get('TABLES_FILE', os.path.join(HERE, 'out', 'PA07_Paper_Tables.xlsx'))
OUT_DIR = os.environ.get('OUT_DIR', os.path.join(HERE, 'out'))
ANCHOR_DATE = '2026-10-15'   # end of the 8 pinned test years
os.makedirs(OUT_DIR, exist_ok=True)
