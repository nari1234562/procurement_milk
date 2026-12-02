from pathlib import Path

BASE_DIR = Path(r"C:\Data_internal_external\TamilNadu_district_wise_data")
DATA_DIR = BASE_DIR
OUTPUT_DIR = BASE_DIR

SUMMARY_CSV = DATA_DIR / "TamilNadu_District_Monthly_Summary.csv"
SUMMARY_XLSX = DATA_DIR / "TamilNadu_District_Monthly_Summary.xlsx"
TRAIN_TABLE_CSV = DATA_DIR / "tamil_nadu_district_training_table.csv"
TRAIN_TABLE_CLEAN_CSV = DATA_DIR / "tamil_nadu_district_training_table_clean.csv"

# Walk-forward origins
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

# Pruned zero-leakage feature sets (Cow-only, Tamil Nadu District-Wise)
# Pruned from 41 -> 30 (Q1) and 35 -> 23 (Q2) via Leave-One-Out ablation on DEV & Holdout
COW_Q1_FEATS = [
    "diff6", "st_diff1", "st_diff2", "st_diff3",
    "spread_st", "reg_diff1", "reg_diff3", "ly_h_delta", "ly_m1_delta",
    "vol_growth_ch3", "mcc_ch3",
    "thi_stress", "tn_rainfall_anomaly_pct", "summer_lean_shock",
    "ne_monsoon_flag", "sw_monsoon_flag",
    "smp_ch1", "smp_ch3", "smp_ch6", "ghee_ch3",
    "feed_ch1", "feed_ch3", "maize_ch3",
    "nielsen_curd_ch1", "nielsen_curd_ch3",
    "dairy_gross_margin_spread", "festive_demand_flag",
    "sin_m", "cos_m", "run_up_share",
]

COW_Q2_FEATS = [
    "diff3", "diff6", "st_diff1", "st_diff3",
    "spread_st", "reg_diff3", "ly_h_delta", "mcc_ch3",
    "thi_stress", "summer_lean_shock", "ne_monsoon_flag", "sw_monsoon_flag",
    "smp_ch3", "smp_ch6", "ghee_ch3", "cpi_ch3", "feed_ch3", "maize_ch3",
    "crude_ch3", "dairy_gross_margin_spread",
    "sin_m", "cos_m", "run_up_share",
]

MODEL_PARAMS = {
    "model_type": "Ridge",
    "alpha_q1": 15.0,
    "alpha_q2": 150.0,
    "recency_q1": None,
    "recency_q2": None,
    "shrink_q1": 1.0,
    "shrink_q2": 1.0,
}
