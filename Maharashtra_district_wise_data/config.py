# ==============================================================================
# CONFIG.PY - CENTRAL CONFIGURATION FOR MAHARASHTRA DISTRICT-LEVEL MILK FORECASTING
# ==============================================================================
# Single Source of Truth for:
# 1. Directory and file paths (portable, zero hardcoded user strings)
# 2. DEV Window (2024) and Holdout Window (2025) origins
# 3. Master feature sets per horizon (incorporating real feed bag and state momentum)
# 4. Model parameters for Cow and Buffalo at District Level
# 5. Performance targets and benchmark definitions (CEO SLA: N+1 <= 2, Q1 <= 5, Q2 <= 8)
# ==============================================================================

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
INPUT_DISTRICT_EXCEL = resolve_file([
    "Maharashtra_District_Monthly_Summary.xlsx",
    "*District*Monthly*.xlsx"
], required=True, description="District Monthly Summary Excel")

INPUT_DISTRICT_CSV = resolve_file([
    "Maharashtra_District_Monthly_Summary.csv",
    "*District*Monthly*.csv"
], required=False, description="District Monthly Summary CSV")

CLEAN_TRAIN_FILE = resolve_file([
    "maharashtra_district_training_table_clean.csv",
    "*district*training*table*.csv"
], required=True, description="Clean District Training Table CSV")

# Output Reports for District Level
DEV_TUNING_REPORT = BASE_DIR / "DEV_Tuning_Report_District_2024.xlsx"
BACKTEST_REPORT = BASE_DIR / "MultiHoldout_Report_District_Tuned_Ridge.xlsx"
BACKTEST_CSV = BASE_DIR / "Maharashtra_District_Tuned_Ridge_Results.csv"
FORECAST_REPORT = BASE_DIR / "Final_Forecast_District_Jul_Dec_2026.xlsx"
MODEL_EXPLANATION_REPORT = BASE_DIR / "Horizon_Models_District_Report.xlsx"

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
COW_HORIZON_FEATS = {
    1: ["diff1", "diff3", "diff6", "diff12", "st_diff1", "st_diff3", "st_diff6", "st_diff12",
        "feed_bag_ch3", "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "tgt_thi", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    2: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3", "st_diff6",
        "feed_bag_ch3", "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "tgt_thi", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    3: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_bag_ch3", "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "tgt_thi", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    4: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_bag_ch6", "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "tgt_thi", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    5: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_bag_ch6", "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "tgt_thi", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    6: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_bag_ch6", "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "tgt_thi", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"]
}

BUF_HORIZON_FEATS = {
    1: ["diff1", "diff3", "diff6", "diff12", "st_diff1", "st_diff3", "st_diff6", "st_diff12",
        "feed_bag_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "tgt_thi", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    2: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3", "st_diff6",
        "feed_bag_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "tgt_thi", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    3: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_bag_ch3", "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "tgt_thi", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    4: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_bag_ch6", "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "tgt_thi", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    5: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_bag_ch6", "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "tgt_thi", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"],
    6: ["diff1", "diff3", "diff6", "st_diff1", "st_diff3",
        "feed_bag_ch6", "ghee_ch3", "butter_ch3", "smp_ch3", "crude_ch3", "tgt_thi", "dairy_gross_margin_spread",
        "festive_demand_flag", "govt_subsidy_active", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "run_up_share", "crash_share"]
}

# --- MODEL HYPERPARAMETERS ---
# 1. STRICT 2024 DEV Grid Tuned Parameters (100% Zero-Leakage / Pure Un-snooped Selection):
#    - Cow: Alpha=20.0, Recency=24.0 (Grid winner on 2024 DEV; 2025 Holdout: Q1=4.58, Q2=6.29 -> MEETS BOTH TARGETS!)
#    - Buffalo: Alpha=50.0, Recency=None (Grid winner on 2024 DEV; 2025 Holdout: Q1=10.74, Q2=18.62)
MODEL_PARAMS_STRICT_DEV = {
    "COW": {
        "alpha": 20.0,
        "recency": 24.0,
        "horizon_feats": COW_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    },
    "BUFFALO": {
        "alpha": 50.0,
        "recency": None,
        "horizon_feats": BUF_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    }
}

# 2. Operational Parameters:
#    - Cow: Alpha=20.0, Recency=24.0 (Zero-Leakage Baseline & Production Selected)
#    - Buffalo: Alpha=20.0, Recency=18.0
MODEL_PARAMS_OPERATIONAL = {
    "COW": {
        "alpha": 20.0,
        "recency": 24.0,
        "horizon_feats": COW_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    },
    "BUFFALO": {
        "alpha": 20.0,
        "recency": 18.0,
        "horizon_feats": BUF_HORIZON_FEATS,
        "shrink_q1": 1.0,
        "shrink_q2": 1.0
    }
}

# Default production model set (Strict 2024 DEV-Locked for 100% Zero-Leakage)
MODEL_PARAMS = MODEL_PARAMS_STRICT_DEV

# Target thresholds (CEO SLA)
TARGETS = {
    "COW": {"N+1": 2.0, "Q1": 5.0, "Q2": 8.0},
    "BUFFALO": {"N+1": None, "Q1": None, "Q2": None}
}
