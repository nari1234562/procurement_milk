# ==============================================================================
# CONFIG.PY - CENTRAL CONFIGURATION FOR ANDHRA PRADESH CHILLING-CENTRE MILK FORECASTING
# ==============================================================================
# Single Source of Truth for:
# 1. Directory and file paths (portable, robust to file lock collisions)
# 2. DEV Window (2024) and Holdout Window (2025) origins across 47 chilling centres
# 3. Master feature sets per horizon (incorporating AP Nielsen demand and excluding MH feed bag / competitor rates)
# 4. Model parameters for Cow and Buffalo at Chilling Centre Level
# 5. Performance targets and benchmark definitions (CEO SLA: N+1 <= 2.0, Q1 <= 5.0, Q2 <= 8.0)
# ==============================================================================

from __future__ import annotations
import pandas as pd
from pathlib import Path

# --- DIRECTORIES & FILES ---
BASE_DIR = Path(__file__).resolve().parent

INPUT_CC_CSV = BASE_DIR / "AndhraPradesh_Chilling_Centre_Monthly_Summary.csv"
INPUT_CC_EXCEL = BASE_DIR / "AndhraPradesh_Chilling_Centre_Monthly_Summary.xlsx"
CLEAN_TRAIN_FILE = BASE_DIR / "andhra_pradesh_cc_training_table.csv"

# Output Reports for Andhra Pradesh CC Level
DEV_TUNING_REPORT = BASE_DIR / "DEV_Tuning_Report_AndhraPradesh_2024.xlsx"
BACKTEST_REPORT = BASE_DIR / "MultiHoldout_Report_AndhraPradesh_Tuned_Ridge.xlsx"
BACKTEST_CSV = BASE_DIR / "AndhraPradesh_CC_Tuned_Ridge_Results.csv"
FORECAST_REPORT = BASE_DIR / "Final_Forecast_AndhraPradesh_Jul_Dec_2026.xlsx"
MODEL_EXPLANATION_REPORT = BASE_DIR / "Horizon_Models_AndhraPradesh_Report.xlsx"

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
# Andhra Pradesh adaptation:
#   - Excluded MH competitor rates and feed bag prices
#   - Genuine feed commodity: feed_ch3 (Soybean Meal % change)
#   - Retail consumer demand: nielsen_curd_ch3, nielsen_bev_ch3 (Vijayawada-TT + Vizag-TT)
#   - Macro & Dairy wholesale: smp_ch3, smp_ch6, ghee_ch3, butter_ch3, cpi_ch3, crude_ch3
#   - Processing spread: dairy_gross_margin_spread
#   - Interventions & Regimes: run_up_share, crash_share, sin_m, cos_m, tgt_summer, tgt_monsoon
COW_HORIZON_FEATS = {
    1: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3", "st_diff6",
        "dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share", "summer_lean_shock",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3",
        "smp_ch3", "smp_ch6", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    2: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3", "st_diff6",
        "dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share", "summer_lean_shock",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3",
        "smp_ch3", "smp_ch6", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    3: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share", "summer_lean_shock",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3",
        "smp_ch3", "smp_ch6", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    4: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3",
        "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    5: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3",
        "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    6: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3",
        "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"]
}

BUF_HORIZON_FEATS = {
    1: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3", "st_diff6",
        "dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share", "summer_lean_shock",
        "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    2: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3", "st_diff6",
        "dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share", "summer_lean_shock",
        "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    3: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share", "summer_lean_shock",
        "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    4: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share",
        "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    5: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share",
        "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    6: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share",
        "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"]
}

# --- MODEL HYPERPARAMETERS (Strict 2024 DEV Grid #1 Winners) ---
MODEL_PARAMS = {
    "COW": {
        "alpha": 100.0,
        "recency": None,
        "horizon_feats": COW_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    },
    "BUFFALO": {
        "alpha": 100.0,
        "recency": 12.0,
        "horizon_feats": BUF_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    }
}

# --- CEO PERFORMANCE TARGETS (SLA) ---
# Cow is evaluated against <= 5.0 (Q1) and <= 8.0 (Q2); Buffalo has no contractual SLA target.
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
