# ==============================================================================
# CONFIG.PY - CENTRAL CONFIGURATION FOR ANDHRA PRADESH DISTRICT-LEVEL FORECASTING
# ==============================================================================
# Single Source of Truth for:
# 1. Directory and file paths for 17 Andhra Pradesh Administrative Districts
# 2. DEV Window (2024) and Holdout Window (2025) origins across all 17 districts
# 3. Master feature sets per horizon (incorporating genuine AP Nielsen demand & external drivers)
# 4. Model parameters for Cow and Buffalo at District Level
# 5. Performance targets (CEO SLA: N+1 <= 2.0, Q1 <= 5.0, Q2 <= 8.0)
# ==============================================================================

from __future__ import annotations
import pandas as pd
from pathlib import Path

# --- DIRECTORIES & FILES ---
BASE_DIR = Path(__file__).resolve().parent

INPUT_DIST_CSV = BASE_DIR / "AndhraPradesh_District_Monthly_Summary.csv"
INPUT_DIST_EXCEL = BASE_DIR / "AndhraPradesh_District_Monthly_Summary.xlsx"
CLEAN_TRAIN_FILE = BASE_DIR / "andhra_pradesh_district_training_table.csv"

# Output Reports for Andhra Pradesh District Level
DEV_TUNING_REPORT = BASE_DIR / "DEV_Tuning_Report_AndhraPradesh_District_2024.xlsx"
BACKTEST_REPORT = BASE_DIR / "MultiHoldout_Report_AndhraPradesh_District_Tuned_Ridge.xlsx"
BACKTEST_CSV = BASE_DIR / "AndhraPradesh_District_Tuned_Ridge_Results.csv"
FORECAST_REPORT = BASE_DIR / "Final_Forecast_AndhraPradesh_District_Jul_Dec_2026.xlsx"
MODEL_EXPLANATION_REPORT = BASE_DIR / "Horizon_Models_AndhraPradesh_District_Report.xlsx"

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
# Optimized via zero-leakage DEV + Walk-Forward ablation:
# - Q1 (h=1..3): Pruned stale 6m SMP & redundant lags; added prior-year seasonal deltas (ly_h_delta, ly_m1_delta),
#                regional momentum (reg_diff1, reg_diff3), 6M EMA deviation (ema6_gap), MCC expansion (mcc_ch3)
# - Q2 (h=4..6): Pruned noisy short-term clutter; focused on structural seasonal cycles, regional drift & SMP/feed
COW_HORIZON_FEATS = {
    1: ["diff1", "st_diff1", "st_diff2", "st_diff3",
        "spread_st", "spread_st_diff1", "price_accel", "vol_ch1", "vol_growth_ch3",
        "buffalo_share", "summer_lean_shock", "thi_stress", "thi_ch1",
        "feed_ch1", "feed_ch3", "nielsen_curd_ch1", "nielsen_bev_ch3",
        "smp_ch1", "smp_ch3",
        "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "run_up_share", "crash_share",
        "ly_h_delta", "ly_m1_delta", "reg_diff1", "reg_diff3", "mcc_ch3", "ema6_gap"],
    2: ["diff1", "diff6", "st_diff1", "st_diff2", "st_diff3", "st_diff6",
        "spread_st", "spread_st_diff1", "price_accel", "vol_growth_ch3",
        "buffalo_share", "summer_lean_shock", "thi_stress", "thi_ch1",
        "feed_ch3", "nielsen_curd_ch1", "nielsen_bev_ch3",
        "smp_ch3",
        "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "run_up_share", "crash_share",
        "ly_h_delta", "ly_m1_delta", "reg_diff1", "reg_diff3", "mcc_ch3", "ema6_gap"],
    3: ["diff1", "diff6", "st_diff1", "st_diff3", "st_diff6",
        "spread_st", "price_accel", "vol_growth_ch3",
        "buffalo_share", "summer_lean_shock", "thi_stress",
        "feed_ch3", "nielsen_curd_ch1", "nielsen_bev_ch3",
        "smp_ch3",
        "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "run_up_share", "crash_share",
        "ly_h_delta", "ly_m1_delta", "reg_diff1", "reg_diff3", "mcc_ch3", "ema6_gap"],
    4: ["diff1", "diff6", "diff12", "st_diff1", "st_diff3", "st_diff6",
        "spread_st", "buffalo_share",
        "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "smp_ch6", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "run_up_share",
        "ly_h_delta", "reg_diff3"],
    5: ["diff1", "diff6", "diff12", "st_diff1", "st_diff3", "st_diff6",
        "spread_st", "buffalo_share",
        "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "smp_ch6", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "run_up_share",
        "ly_h_delta", "reg_diff3"],
    6: ["diff1", "diff6", "diff12", "st_diff1", "st_diff3", "st_diff6",
        "spread_st", "buffalo_share",
        "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "smp_ch6", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "run_up_share",
        "ly_h_delta", "reg_diff3"]
}

BUF_HORIZON_FEATS = {
    1: ["diff1", "diff2", "diff3", "st_diff1", "st_diff2", "st_diff3",
        "spread_st", "spread_st_diff1", "price_accel", "volatility_3m", "vol_ch1", "vol_growth_ch3",
        "buffalo_share", "summer_lean_shock", "thi_stress", "thi_ch1",
        "feed_ch1", "feed_ch3", "nielsen_bev_ch3", "ghee_ch1", "ghee_ch3", "butter_ch1", "butter_ch3", "smp_ch1", "smp_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    2: ["diff1", "diff2", "diff3", "diff6", "st_diff1", "st_diff2", "st_diff3", "st_diff6",
        "spread_st", "spread_st_diff1", "price_accel", "volatility_3m", "vol_growth_ch3",
        "buffalo_share", "summer_lean_shock", "thi_stress", "thi_ch1",
        "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    3: ["diff1", "diff2", "diff3", "diff6", "st_diff1", "st_diff3", "st_diff6",
        "spread_st", "price_accel", "volatility_3m", "vol_growth_ch3",
        "buffalo_share", "summer_lean_shock", "thi_stress",
        "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    4: ["diff1", "diff3", "diff6", "diff12", "st_diff1", "st_diff3", "st_diff6", "st_diff12",
        "spread_st", "vol_growth_ch3", "buffalo_share",
        "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share",
        "ly_h_delta", "reg_diff3", "mcc_ch3", "ema6_gap"],
    5: ["diff1", "diff3", "diff6", "diff12", "st_diff1", "st_diff3", "st_diff6", "st_diff12",
        "spread_st", "vol_growth_ch3", "buffalo_share",
        "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share",
        "ly_h_delta", "reg_diff3", "mcc_ch3", "ema6_gap"],
    6: ["diff1", "diff3", "diff6", "diff12", "st_diff1", "st_diff3", "st_diff6", "st_diff12",
        "spread_st", "vol_growth_ch3", "buffalo_share",
        "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share",
        "ly_h_delta", "reg_diff3", "mcc_ch3", "ema6_gap"]
}

# --- MODEL HYPERPARAMETERS (Strict 2024 DEV Grid #1 Winners) ---
MODEL_PARAMS = {
    "COW": {
        "alpha": 10.0,
        "alpha_q2": 10.0,
        "recency": None,
        "horizon_feats": COW_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    },
    "BUFFALO": {
        "alpha": 300.0,
        "alpha_q2": 300.0,
        "recency": 18.0,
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
        "N+1": None,
        "Q1": None,
        "Q2": None,
        "metric_unit": "Rs/kg FAT"
    }
}
