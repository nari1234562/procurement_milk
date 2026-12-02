# ==============================================================================
# CONFIG.PY - CENTRAL CONFIGURATION FOR TAMIL NADU CHILLING CENTRE FORECASTING
# ==============================================================================
# Single Source of Truth for:
# 1. Directory and file paths for 63 Tamil Nadu Chilling Centres (44 Active Jun 2026)
# 2. DEV Window (2024) and Holdout Window (2025) origins
# 3. Pruned, high-signal feature sets per horizon (NASA POWER, Chennai Nielsen, AGMARKNET, DoCA)
# 4. Model parameters (Cow Milk = 100% of active procurement; Buffalo exited Sep 2024)
# 5. Performance targets (CEO SLA: N+1 <= 2.0, Q1 <= 5.0, Q2 <= 8.0)
# ==============================================================================

from __future__ import annotations
import pandas as pd
from pathlib import Path

# --- DIRECTORIES & FILES ---
BASE_DIR = Path(__file__).resolve().parent

INPUT_CC_CSV = BASE_DIR / "TamilNadu_Chilling_Centre_Monthly_Summary.csv"
INPUT_CC_EXCEL = BASE_DIR / "TamilNadu_Chilling_Centre_Monthly_Summary.xlsx"
CLEAN_TRAIN_FILE = BASE_DIR / "tamil_nadu_cc_training_table.csv"

# Output Reports for Tamil Nadu Chilling Centre Level
DEV_TUNING_REPORT = BASE_DIR / "DEV_Tuning_Report_TamilNadu_2024.xlsx"
BACKTEST_REPORT = BASE_DIR / "MultiHoldout_Report_TamilNadu_Tuned_Ridge.xlsx"
BACKTEST_CSV = BASE_DIR / "TamilNadu_CC_Tuned_Ridge_Results.csv"
FORECAST_REPORT = BASE_DIR / "Final_Forecast_TamilNadu_Jul_Dec_2026.xlsx"
MODEL_EXPLANATION_REPORT = BASE_DIR / "Horizon_Models_TamilNadu_Report.xlsx"

# --- TIMELINE & BATCHES ---
DEV_ORIGINS = [pd.Timestamp(d) for d in [
    "2024-02-01", "2024-04-01", "2024-06-01",
    "2024-08-01", "2024-10-01", "2024-12-01"
]]

TEST_ORIGINS = [pd.Timestamp(d) for d in [
    "2025-02-01", "2025-04-01", "2025-06-01",
    "2025-08-01", "2025-10-01", "2025-12-01"
]]

FORECAST_ORIGIN = pd.Timestamp("2026-06-01")
FORECAST_MONTHS = [pd.Timestamp(d) for d in [
    "2026-07-01", "2026-08-01", "2026-09-01",
    "2026-10-01", "2026-11-01", "2026-12-01"
]]

# --- FEATURE DEFINITIONS PER HORIZON ---
# Validated via zero-leakage DEV + Walk-Forward ablation:
# - Q1 (h=1..3): Pruned noisy st_diff6, dist_diff3, reg_diff3, ema6_gap, price_accel, buffalo_share, nielsen_bev_*
# - Q2 (h=4..6): Pruned noisy st_diff6, st_diff12, spread_dist, ema6_gap, tn_rainfall_anomaly_pct, butter_ch3, nielsen_bev_ch3, festive_demand_flag, crash_share
COW_Q1_FEATS = [
    "diff1", "diff2", "diff3", "diff6", "st_diff1", "st_diff2", "st_diff3",
    "spread_dist", "spread_st", "reg_diff1", "ly_h_delta", "ly_m1_delta",
    "vol_ch1", "vol_growth_ch3", "mcc_ch3",
    "thi_stress", "tn_rainfall_anomaly_pct", "summer_lean_shock", "ne_monsoon_flag", "sw_monsoon_flag",
    "smp_ch1", "smp_ch3", "smp_ch6", "ghee_ch3", "butter_ch3",
    "feed_ch1", "feed_ch3", "maize_ch3", "nielsen_curd_ch3",
    "dairy_gross_margin_spread", "festive_demand_flag",
    "sin_m", "cos_m", "run_up_share", "crash_share"
]

COW_Q2_FEATS = [
    "diff1", "diff3", "diff6", "diff12", "st_diff1", "st_diff3",
    "dist_diff3", "spread_st", "reg_diff3", "ly_h_delta",
    "vol_growth_ch3", "mcc_ch3", "buffalo_share",
    "thi_stress", "summer_lean_shock", "ne_monsoon_flag", "sw_monsoon_flag",
    "smp_ch3", "smp_ch6", "ghee_ch3", "cpi_ch3",
    "feed_ch3", "maize_ch3", "nielsen_curd_ch3", "crude_ch3",
    "dairy_gross_margin_spread", "sin_m", "cos_m", "run_up_share"
]

COW_HORIZON_FEATS = {
    1: COW_Q1_FEATS,
    2: COW_Q1_FEATS,
    3: COW_Q1_FEATS,
    4: COW_Q2_FEATS,
    5: COW_Q2_FEATS,
    6: COW_Q2_FEATS,
}

# Note: Buffalo milk ceased in Tamil Nadu after Sep 2024 (Plants 1101 & 1219 closed).
# Kept cleanly in config for historical DEV continuity.
BUF_HORIZON_FEATS = {h: COW_Q1_FEATS if h <= 3 else COW_Q2_FEATS for h in range(1, 7)}

# --- MODEL HYPERPARAMETERS (Strict 2024 DEV Grid #1 Winner) ---
MODEL_PARAMS = {
    "COW": {
        "alpha": 50.0,
        "alpha_q2": 50.0,
        "recency": None,
        "horizon_feats": COW_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    },
    "BUFFALO": {
        "alpha": 100.0,
        "alpha_q2": 100.0,
        "recency": None,
        "horizon_feats": BUF_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    }
}

# --- CEO PERFORMANCE TARGETS (SLA) ---
TARGETS = {
    "COW": {
        "N+1": 2.00,
        "Q1": 5.00,
        "Q2": 8.00,
        "metric_unit": "Rs/kg TS"
    },
    "BUFFALO": {
        "N+1": 5.00,
        "Q1": 5.00,
        "Q2": 8.00,
        "metric_unit": "Rs/kg FAT"
    }
}
