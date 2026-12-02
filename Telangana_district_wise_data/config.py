# ==============================================================================
# CONFIG.PY - CENTRAL CONFIGURATION FOR TELANGANA DISTRICT MILK FORECASTING
# ==============================================================================
# Single Source of Truth for:
# 1. Directory and file paths (portable, robust to file lock collisions)
# 2. DEV Window (2024) and Holdout Window (2025) origins
# 3. Master feature sets per horizon (incorporating Nielsen demand and excluding feed bag / competitor rates)
# 4. Model parameters for Cow and Buffalo at District Level
# 5. Performance targets and benchmark definitions (CEO SLA: N+1 <= 2.0, Q1 <= 5.0, Q2 <= 8.0)
# ==============================================================================

from __future__ import annotations
import pandas as pd
from pathlib import Path

# --- DIRECTORIES & FILES (PORTABLE) ---
BASE_DIR = Path(__file__).resolve().parent
SEARCH_DIRS = [BASE_DIR, BASE_DIR.parent, Path.cwd()]
downloads_dir = Path.home() / "Downloads"
if downloads_dir.exists():
    SEARCH_DIRS.append(downloads_dir)

def resolve_file(patterns: list, required: bool = True, description: str = "File") -> Path:
    for d in SEARCH_DIRS:
        if not d.exists():
            continue
        for pat in patterns:
            p = d / pat
            if p.exists() and p.is_file():
                return p
            matches = [m for m in d.glob(pat) if m.is_file()]
            if matches:
                return matches[0]
    if required:
        raise FileNotFoundError(
            f"Required {description} matching {patterns} not found across search directories: {[str(d) for d in SEARCH_DIRS]}"
        )
    return None

# District Base Tables
INPUT_DISTRICT_CSV = resolve_file([
    "Telangana_District_Monthly_Summary.csv",
    "*District*Monthly*.csv"
], required=True, description="Telangana District Monthly Summary CSV")

INPUT_DISTRICT_EXCEL = resolve_file([
    "Telangana_District_Monthly_Summary.xlsx",
    "Telangana_District_Monthly_Summary_new.xlsx",
    "*District*Monthly*.xlsx"
], required=False, description="Telangana District Monthly Summary Excel")

CLEAN_TRAIN_FILE = resolve_file([
    "telangana_district_training_table_clean.csv",
    "*district*training*table*.csv"
], required=True, description="Clean Telangana District Training Table CSV")

# Output Reports for Telangana District Level
DEV_TUNING_REPORT = BASE_DIR / "DEV_Tuning_Report_Telangana_District_2024.xlsx"
BACKTEST_REPORT = BASE_DIR / "MultiHoldout_Report_Telangana_District_Tuned_Ridge.xlsx"
BACKTEST_CSV = BASE_DIR / "Telangana_District_Tuned_Ridge_Results.csv"
FORECAST_REPORT = BASE_DIR / "Final_Forecast_Telangana_District_Jul_Dec_2026.xlsx"
MODEL_EXPLANATION_REPORT = BASE_DIR / "Horizon_Models_Telangana_District_Report.xlsx"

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
# Telangana District Adaptation:
# Excluded: Maharashtra feed bag prices and competitor rates.
# Included: Genuine AGMARKNET soybean meal (feed_ch3), NASA POWER weather (avg_temp, thi),
#           and Urban Hyderabad Nielsen retail demand (nielsen_curd_ch3, nielsen_bev_ch3, nielsen_paneer_ch3).
COW_HORIZON_FEATS = {
    1: ["diff1", "diff3", "diff6", "diff12", "st_diff1", "st_diff3", "st_diff6", "st_diff12",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3", "nielsen_paneer_ch3",
        "smp_ch3", "smp_ch6", "cpi_ch3", "dairy_gross_margin_spread",
        "avg_temp", "thi",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    2: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3", "st_diff6",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3", "nielsen_paneer_ch3",
        "smp_ch3", "smp_ch6", "cpi_ch3", "dairy_gross_margin_spread",
        "avg_temp", "thi",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    3: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3", "nielsen_paneer_ch3",
        "smp_ch3", "smp_ch6", "cpi_ch3", "dairy_gross_margin_spread",
        "avg_temp", "thi",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    4: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3", "nielsen_paneer_ch3",
        "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "avg_temp", "thi",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    5: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3", "nielsen_paneer_ch3",
        "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "avg_temp", "thi",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    6: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3", "nielsen_paneer_ch3",
        "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "avg_temp", "thi",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"]
}

BUF_HORIZON_FEATS = {
    1: ["diff1", "diff3", "diff6", "diff12", "st_diff1", "st_diff3", "st_diff6", "st_diff12",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_paneer_ch3",
        "ghee_ch3", "butter_ch3", "smp_ch3", "dairy_gross_margin_spread",
        "avg_temp", "thi",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    2: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3", "st_diff6",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_paneer_ch3",
        "ghee_ch3", "butter_ch3", "smp_ch3", "dairy_gross_margin_spread",
        "avg_temp", "thi",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    3: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_paneer_ch3",
        "ghee_ch3", "butter_ch3", "smp_ch3", "dairy_gross_margin_spread",
        "avg_temp", "thi",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    4: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_paneer_ch3",
        "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "avg_temp", "thi",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    5: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_paneer_ch3",
        "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "avg_temp", "thi",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    6: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_ch3", "nielsen_curd_ch3", "nielsen_paneer_ch3",
        "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "dairy_gross_margin_spread",
        "avg_temp", "thi",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"]
}

# --- MODEL HYPERPARAMETERS (Locked by tune_dev.py from 2024 DEV Window) ---
MODEL_PARAMS_STRICT_DEV = {
    "COW": {
        "alpha": 50.0,
        "recency": 18.0,
        "horizon_feats": COW_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    },
    "BUFFALO": {
        "alpha": 20.0,
        "recency": None,
        "horizon_feats": BUF_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    }
}

MODEL_PARAMS_OPERATIONAL = {
    "COW": {
        "alpha": 50.0,
        "recency": 18.0,
        "horizon_feats": COW_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    },
    "BUFFALO": {
        "alpha": 20.0,
        "recency": None,
        "horizon_feats": BUF_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    }
}

MODEL_PARAMS = MODEL_PARAMS_OPERATIONAL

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
