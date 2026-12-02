from pathlib import Path

BASE_DIR = Path(r"C:\Data_internal_external\Karnataka_chilling_centre_data")
DATA_DIR = BASE_DIR
OUTPUT_DIR = BASE_DIR

SUMMARY_CSV = DATA_DIR / "Karnataka_Chilling_Centre_Monthly_Summary.csv"
SUMMARY_XLSX = DATA_DIR / "Karnataka_Chilling_Centre_Monthly_Summary.xlsx"
TRAIN_TABLE_CSV = DATA_DIR / "karnataka_cc_training_table.csv"
TRAIN_TABLE_CLEAN_CSV = DATA_DIR / "karnataka_chilling_centre_training_table_clean.csv"

DEV_ORIGINS = [
    "2024-02-01", "2024-04-01", "2024-06-01",
    "2024-08-01", "2024-10-01", "2024-12-01",
]

TEST_ORIGINS = [
    "2025-02-01", "2025-04-01", "2025-06-01",
    "2025-08-01", "2025-10-01", "2025-12-01",
]

FORECAST_ORIGIN = "2026-06-01"
FORECAST_MONTHS = [
    "2026-07-01", "2026-08-01", "2026-09-01",
    "2026-10-01", "2026-11-01", "2026-12-01",
]

# CEO SLA Targets (Rs/kg TS)
TARGETS = {
    "N+1": 2.00,
    "Q1": 5.00,
    "Q2": 8.00,
}

# Compact zero-leakage feature sets (Cow-only, Karnataka Chilling Centre)
# Selected via DEV tournament + Leave-One-Out ablation to prevent overfitting on 2 active 2025-26 plants
COW_Q1_FEATS = ['ema6_gap', 'spread_st', 'ly_h_delta', 'vol_growth_ch3', 'thi_stress', 'smp_ch1', 'feed_ch1', 'sin_m', 'diff3', 'sw_monsoon_flag', 'summer_lean_shock', 'cos_m', 'smp_ch6', 'maize_ch3', 'nielsen_bev_ch1', 'festive_demand_flag']

COW_Q2_FEATS = ['diff1', 'spread_st', 'ly_h_delta', 'vol_growth_ch3', 'thi_stress', 'summer_lean_shock', 'sw_monsoon_flag', 'ne_monsoon_flag', 'smp_ch3', 'smp_ch6', 'maize_ch3', 'sin_m', 'feed_ch1', 'crude_ch3', 'nielsen_bev_ch1', 'festive_demand_flag']

MODEL_PARAMS = {
    "model_type": "Ridge",
    "alpha_q1": 60.0,
    "alpha_q2": 50.0,
    "recency_q1": None,
    "recency_q2": None,
    "shrink_q1": 1.0,
    "shrink_q2": 1.0,
}
