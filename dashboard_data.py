from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

BASE_ROOT = Path(r"C:\Data_internal_external")

PIPELINES: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("Maharashtra", "Chilling Centre"): {
        "dir": BASE_ROOT / "Maharastra_cow_Buffalo_forecasting",
        "milk_types": ["COW", "BUFFALO"],
        "unit_label": "Chilling Centre",
        "dev_report": "DEV_Tuning_Report_2024.xlsx",
        "backtest_report": "MultiHoldout_Report_Tuned_Ridge_AllFeats.xlsx",
        "backtest_csv": "Maharashtra_CC_Tuned_Ridge_AllFeats_Results.csv",
        "forecast_report": "Final_Forecast_Jul_Dec_2026.xlsx",
        "model_report": "Horizon_Models_Report.xlsx",
        "summary_file": "Maharashtra_Chilling_Centre_External_Features.xlsx",
        "audit_file": None,
        "inventory_file": None,
        "notes": "Uses Samruddhi cattle feed bag prices & composite feed index; 39 Cow + 6 Buffalo active CCs at Jun-26.",
    },
    ("Maharashtra", "District"): {
        "dir": BASE_ROOT / "Maharashtra_district_wise_data",
        "milk_types": ["COW", "BUFFALO"],
        "unit_label": "District",
        "dev_report": "DEV_Tuning_Report_District_2024.xlsx",
        "backtest_report": "MultiHoldout_Report_District_Tuned_Ridge.xlsx",
        "backtest_csv": "Maharashtra_District_Tuned_Ridge_Results.csv",
        "forecast_report": "Final_Forecast_District_Jul_Dec_2026.xlsx",
        "model_report": "Horizon_Models_District_Report.xlsx",
        "summary_file": "Maharashtra_District_Monthly_Summary.xlsx",
        "audit_file": None,
        "inventory_file": "District_vs_ChillingCentre_Feature_Inventory.xlsx",
        "notes": "7 active Cow districts + 3 active Buffalo districts at Jun-26.",
    },
    ("Telangana", "Chilling Centre"): {
        "dir": BASE_ROOT / "Telangana_chilling_centre_data",
        "milk_types": ["COW", "BUFFALO"],
        "unit_label": "Chilling Centre",
        "dev_report": "DEV_Tuning_Report_Telangana_2024.xlsx",
        "backtest_report": "MultiHoldout_Report_Telangana_Tuned_Ridge.xlsx",
        "backtest_csv": "Telangana_CC_Tuned_Ridge_Results.csv",
        "forecast_report": "Final_Forecast_Telangana_Jul_Dec_2026.xlsx",
        "model_report": "Horizon_Models_Telangana_Report.xlsx",
        "summary_file": "Telangana_Chilling_Centre_Monthly_Summary.xlsx",
        "audit_file": "Telangana_Data_Quality_and_Issues_Audit.xlsx",
        "inventory_file": "Telangana_Chilling_Centre_Feature_Inventory.xlsx",
        "notes": "Replaces feed bag with AGMARKNET soybean meal (feed_ch3) & Hyderabad Nielsen retail demand; 3 Cow + 3 Buffalo active CCs.",
    },
    ("Telangana", "District"): {
        "dir": BASE_ROOT / "Telangana_district_wise_data",
        "milk_types": ["COW", "BUFFALO"],
        "unit_label": "District",
        "dev_report": "DEV_Tuning_Report_Telangana_District_2024.xlsx",
        "backtest_report": "MultiHoldout_Report_Telangana_District_Tuned_Ridge.xlsx",
        "backtest_csv": "Telangana_District_Tuned_Ridge_Results.csv",
        "forecast_report": "Final_Forecast_Telangana_District_Jul_Dec_2026.xlsx",
        "model_report": "Horizon_Models_Telangana_District_Report.xlsx",
        "summary_file": "Telangana_District_Monthly_Summary.xlsx",
        "audit_file": "Telangana_District_Data_Quality_and_Audit.xlsx",
        "inventory_file": "Telangana_District_Feature_Inventory.xlsx",
        "notes": "Adds NASA POWER weather (avg_temp, thi) + Hyderabad Nielsen demand; 2 active districts (Ranga Reddy, Medchal-Malkajgiri).",
    },
    ("Tamil Nadu", "Chilling Centre"): {
        "dir": BASE_ROOT / "TamilNadu_chilling_centre_data",
        "milk_types": ["COW"],
        "unit_label": "Chilling Centre",
        "dev_report": "DEV_Tuning_Report_TamilNadu_2024.xlsx",
        "backtest_report": "MultiHoldout_Report_TamilNadu_Tuned_Ridge.xlsx",
        "backtest_csv": "TamilNadu_CC_Tuned_Ridge_Results.csv",
        "forecast_report": "Final_Forecast_TamilNadu_Jul_Dec_2026.xlsx",
        "model_report": "Horizon_Models_TamilNadu_Report.xlsx",
        "summary_file": "TamilNadu_Chilling_Centre_Monthly_Summary.xlsx",
        "audit_file": "TamilNadu_Data_Quality_and_Issues_Audit.xlsx",
        "inventory_file": "TamilNadu_Chilling_Centre_Feature_Inventory.xlsx",
        "notes": "Cow-only (Buffalo exited Sep 2024); 44 active CCs across 10 districts; pruned Q1 (35) & Q2 (29) feature sets.",
    },
    ("Tamil Nadu", "District"): {
        "dir": BASE_ROOT / "TamilNadu_district_wise_data",
        "milk_types": ["COW"],
        "unit_label": "District",
        "dev_report": "DEV_Tuning_Report_TamilNadu_District_2024.xlsx",
        "backtest_report": "MultiHoldout_Report_TamilNadu_District_Tuned_Ridge.xlsx",
        "backtest_csv": "TamilNadu_District_Tuned_Ridge_Results.csv",
        "forecast_report": "Final_Forecast_TamilNadu_District_Jul_Dec_2026.xlsx",
        "model_report": "Horizon_Models_TamilNadu_District_Report.xlsx",
        "summary_file": "TamilNadu_District_Monthly_Summary.xlsx",
        "audit_file": "TamilNadu_District_Data_Quality_and_Issues_Audit.xlsx",
        "inventory_file": "TamilNadu_District_Feature_Inventory.xlsx",
        "notes": "Cow-only across 10 active districts (3 closed districts excluded); LOO-pruned Q1 (30) & Q2 (23) feature sets.",
    },
    ("Karnataka", "Chilling Centre"): {
        "dir": BASE_ROOT / "Karnataka_chilling_centre_data",
        "milk_types": ["COW"],
        "unit_label": "Chilling Centre",
        "dev_report": "DEV_Tuning_Report_Karnataka_CC_2024.xlsx",
        "backtest_report": "MultiHoldout_Report_Karnataka_CC_Tuned_Ridge.xlsx",
        "backtest_csv": "Karnataka_CC_Tuned_Ridge_Results.csv",
        "forecast_report": "Final_Forecast_Karnataka_CC_Jul_Dec_2026.xlsx",
        "model_report": "Horizon_Models_Karnataka_CC_Report.xlsx",
        "summary_file": "Karnataka_Chilling_Centre_Monthly_Summary.xlsx",
        "audit_file": "Karnataka_CC_Data_Quality_and_Issues_Audit.xlsx",
        "inventory_file": "Karnataka_CC_Feature_Inventory.xlsx",
        "notes": "Cow-only across 2 active CCs (Channarayapatna, Malavalli); compact 16-feature set + Alpha=100 prevents overfitting.",
    },
    ("Karnataka", "District"): {
        "dir": BASE_ROOT / "Karnataka_district_wise_data",
        "milk_types": ["COW"],
        "unit_label": "District",
        "dev_report": "DEV_Tuning_Report_Karnataka_District_2024.xlsx",
        "backtest_report": "MultiHoldout_Report_Karnataka_District_Tuned_Ridge.xlsx",
        "backtest_csv": "Karnataka_District_Tuned_Ridge_Results.csv",
        "forecast_report": "Final_Forecast_Karnataka_District_Jul_Dec_2026.xlsx",
        "model_report": "Horizon_Models_Karnataka_District_Report.xlsx",
        "summary_file": "Karnataka_District_Monthly_Summary.xlsx",
        "audit_file": "Karnataka_District_Data_Quality_and_Issues_Audit.xlsx",
        "inventory_file": "Karnataka_District_Feature_Inventory.xlsx",
        "notes": "Cow-only across 2 active districts (Hassan, Mandya); compact 16-feature set + Alpha=100.",
    },
    ("Andhra Pradesh", "Chilling Centre"): {
        "dir": BASE_ROOT / "AndhraPradesh_chilling_centre_data",
        "milk_types": ["COW", "BUFFALO"],
        "unit_label": "Chilling Centre",
        "dev_report": "DEV_Tuning_Report_AndhraPradesh_2024.xlsx",
        "backtest_report": "MultiHoldout_Report_AndhraPradesh_Tuned_Ridge.xlsx",
        "backtest_csv": "AndhraPradesh_CC_Tuned_Ridge_Results.csv",
        "forecast_report": "Final_Forecast_AndhraPradesh_Jul_Dec_2026.xlsx",
        "model_report": "Horizon_Models_AndhraPradesh_Report.xlsx",
        "summary_file": "AndhraPradesh_Chilling_Centre_Monthly_Summary.xlsx",
        "audit_file": "AndhraPradesh_Data_Quality_and_Issues_Audit.xlsx",
        "inventory_file": "AndhraPradesh_Chilling_Centre_Feature_Inventory.xlsx",
        "notes": "16 active Cow + 6 active Buffalo CCs; integrates Vijayawada/Vizag Nielsen retail demand & regional momentum.",
    },
    ("Andhra Pradesh", "District"): {
        "dir": BASE_ROOT / "AndhraPradesh_district_wise_data",
        "milk_types": ["COW", "BUFFALO"],
        "unit_label": "District",
        "dev_report": "DEV_Tuning_Report_AndhraPradesh_District_2024.xlsx",
        "backtest_report": "MultiHoldout_Report_AndhraPradesh_District_Tuned_Ridge.xlsx",
        "backtest_csv": "AndhraPradesh_District_Tuned_Ridge_Results.csv",
        "forecast_report": "Final_Forecast_AndhraPradesh_District_Jul_Dec_2026.xlsx",
        "model_report": "Horizon_Models_AndhraPradesh_District_Report.xlsx",
        "summary_file": "AndhraPradesh_District_Monthly_Summary.xlsx",
        "audit_file": "AndhraPradesh_District_Data_Quality_and_Issues_Audit.xlsx",
        "inventory_file": "AndhraPradesh_District_Feature_Inventory.xlsx",
        "notes": "7 active Cow + 4 active Buffalo districts; Q1/Q2 pruned via LOO ablation.",
    },
}

FEATURE_CATALOG: Dict[str, Tuple[str, str]] = {
    # Created / ARIMAX Momentum & Lags
    "diff1": ("Created (ARIMAX Momentum)", "1-month unit rate change (rate_t - rate_{t-1})"),
    "diff2": ("Created (ARIMAX Momentum)", "2-month unit rate change"),
    "diff3": ("Created (ARIMAX Momentum)", "3-month unit rate change (quarterly momentum)"),
    "diff6": ("Created (ARIMAX Momentum)", "6-month unit rate change (semi-annual trend)"),
    "diff12": ("Created (ARIMAX Momentum)", "12-month YoY unit rate change (annual anchor)"),
    "st_diff1": ("Created (ARIMAX Momentum)", "1-month volume-weighted state baseline change"),
    "st_diff2": ("Created (ARIMAX Momentum)", "2-month volume-weighted state baseline change"),
    "st_diff3": ("Created (ARIMAX Momentum)", "3-month volume-weighted state baseline change"),
    "st_diff6": ("Created (ARIMAX Momentum)", "6-month volume-weighted state baseline change"),
    "st_diff12": ("Created (ARIMAX Momentum)", "12-month volume-weighted state baseline change"),
    "dist_diff3": ("Created (ARIMAX Momentum)", "3-month district baseline rate change"),
    "reg_diff1": ("Created (ARIMAX Momentum)", "1-month regional baseline rate change"),
    "reg_diff3": ("Created (ARIMAX Momentum)", "3-month regional baseline rate change"),
    "spread_st": ("Created (ARIMAX Momentum)", "Unit rate spread vs state volume-weighted baseline"),
    "spread_st_diff1": ("Created (ARIMAX Momentum)", "1-month change in unit-vs-state spread"),
    "spread_dist": ("Created (ARIMAX Momentum)", "Unit rate spread vs district baseline"),
    "ema6_gap": ("Created (ARIMAX Momentum)", "Deviation from 6-month Exponential Moving Average"),
    "price_accel": ("Created (ARIMAX Momentum)", "Rate acceleration (2nd difference of rate)"),
    "volatility_3m": ("Created (ARIMAX Momentum)", "3-month rolling rate volatility"),
    "ly_h_delta": ("Created (ARIMAX Momentum)", "Prior-year seasonal delta for target horizon month"),
    "ly_m1_delta": ("Created (ARIMAX Momentum)", "Prior-year 1-month seasonal delta"),
    # Internal Procurement Features
    "vol_ch1": ("Internal (Procurement)", "1-month procurement volume % change"),
    "vol_growth_ch3": ("Internal (Procurement)", "3-month procurement volume % growth"),
    "mcc_ch3": ("Internal (Procurement)", "3-month change in active MCC count"),
    "buffalo_share": ("Internal (Procurement)", "Cumulative Buffalo share of procurement volume"),
    # External Drivers
    "feed_bag_ch3": ("External (Feed Cost)", "3-month % change in Samruddhi cattle feed bag price"),
    "feed_bag_ch6": ("External (Feed Cost)", "6-month % change in Samruddhi cattle feed bag price"),
    "feed_ch1": ("External (Feed Cost)", "1-month % change in AGMARKNET soybean meal price"),
    "feed_ch3": ("External (Feed Cost)", "3-month % change in AGMARKNET soybean meal price"),
    "maize_ch3": ("External (Feed Cost)", "3-month % change in maize price"),
    "smp_ch1": ("External (Dairy Commodity)", "1-month % change in Skimmed Milk Powder (SMP) price"),
    "smp_ch3": ("External (Dairy Commodity)", "3-month % change in SMP price"),
    "smp_ch6": ("External (Dairy Commodity)", "6-month % change in SMP price"),
    "ghee_ch1": ("External (Dairy Commodity)", "1-month % change in Ghee price"),
    "ghee_ch3": ("External (Dairy Commodity)", "3-month % change in Ghee price"),
    "butter_ch1": ("External (Dairy Commodity)", "1-month % change in Butter price"),
    "butter_ch3": ("External (Dairy Commodity)", "3-month % change in Butter price"),
    "cpi_ch3": ("External (Macro)", "3-month % change in Consumer Price Index (CPI)"),
    "crude_ch3": ("External (Macro)", "3-month % change in Indian Crude Basket (INR/bbl)"),
    "nielsen_curd_ch1": ("External (Nielsen Retail)", "1-month % change in urban retail Curd demand"),
    "nielsen_curd_ch3": ("External (Nielsen Retail)", "3-month % change in urban retail Curd demand"),
    "nielsen_bev_ch1": ("External (Nielsen Retail)", "1-month % change in urban retail Dairy Beverages"),
    "nielsen_bev_ch3": ("External (Nielsen Retail)", "3-month % change in urban retail Dairy Beverages"),
    "nielsen_paneer_ch3": ("External (Nielsen Retail)", "3-month % change in urban retail Paneer demand"),
    "avg_temp": ("External (Weather)", "Monthly average temperature (NASA POWER)"),
    "thi": ("External (Weather)", "Temperature-Humidity Index (cattle heat stress)"),
    "thi_ch1": ("External (Weather)", "1-month change in THI"),
    "thi_stress": ("External (Weather)", "Heat stress indicator above THI threshold"),
    "tn_rainfall_anomaly_pct": ("External (Weather)", "Rainfall anomaly % vs historical normal"),
    # Created Economics, Seasonality & Regimes
    "dairy_gross_margin_spread": ("Created (Economics)", "Processor gross margin: (0.085*SMP + 0.045*Butter) - Base Rs/Ltr"),
    "sin_m": ("Created (Seasonality)", "Fourier sine harmonic (12-month seasonal cycle)"),
    "cos_m": ("Created (Seasonality)", "Fourier cosine harmonic (12-month seasonal cycle)"),
    "tgt_summer": ("Created (Seasonality)", "Target month in Summer lean season (Mar–May)"),
    "tgt_monsoon": ("Created (Seasonality)", "Target month in Monsoon flush season (Jun–Sep)"),
    "summer_lean_shock": ("Created (Seasonality)", "Summer lean supply shock indicator"),
    "sw_monsoon_flag": ("Created (Seasonality)", "Southwest monsoon flag (Jun–Sep)"),
    "ne_monsoon_flag": ("Created (Seasonality)", "Northeast monsoon flag (Oct–Dec)"),
    "festive_demand_flag": ("Created (Seasonality)", "Festive demand window (Aug–Nov)"),
    "govt_subsidy_active": ("Created (Structural Regime)", "Share of horizon in 2023–24 Govt Milk Subsidy window"),
    "run_up_share": ("Created (Structural Regime)", "Share of horizon in 2022–23 procurement price run-up"),
    "crash_share": ("Created (Structural Regime)", "Share of horizon in 2023–24 procurement price crash"),
}


def load_config_module(state: str, level: str) -> Any:
    cfg_path = PIPELINES[(state, level)]["dir"] / "config.py"
    spec = importlib.util.spec_from_file_location(f"cfg_{state}_{level}".replace(" ", "_"), cfg_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_horizon_features(cfg: Any, milk_type: str) -> Dict[int, List[str]]:
    mt = milk_type.upper()
    if mt == "COW":
        if hasattr(cfg, "COW_HORIZON_FEATS"):
            return cfg.COW_HORIZON_FEATS
        return {h: cfg.COW_Q1_FEATS if h <= 3 else cfg.COW_Q2_FEATS for h in range(1, 7)}
    if hasattr(cfg, "BUF_HORIZON_FEATS"):
        return cfg.BUF_HORIZON_FEATS
    return {h: cfg.COW_Q1_FEATS if h <= 3 else cfg.COW_Q2_FEATS for h in range(1, 7)}


def get_model_hyperparams(cfg: Any, milk_type: str) -> Dict[str, Any]:
    mp = cfg.MODEL_PARAMS
    mt = milk_type.upper()
    if mt in mp:
        sub = mp[mt]
        return {
            "alpha_q1": sub.get("alpha", 100.0),
            "alpha_q2": sub.get("alpha_q2", sub.get("alpha", 100.0)),
            "recency_q1": sub.get("recency", None),
            "recency_q2": sub.get("recency", None),
        }
    return {
        "alpha_q1": mp.get("alpha_q1", 100.0),
        "alpha_q2": mp.get("alpha_q2", 100.0),
        "recency_q1": mp.get("recency_q1", None),
        "recency_q2": mp.get("recency_q2", None),
    }


def explain_horizon_selection(state: str, level: str, h: int, feats: List[str], prev_feats: Optional[List[str]]) -> str:
    added = sorted(set(feats) - set(prev_feats)) if prev_feats is not None else []
    removed = sorted(set(prev_feats) - set(feats)) if prev_feats is not None else []
    parts = [f"**N+{h} ({len(feats)} features):**"]
    if h == 1:
        parts.append("Full short-term anchor: keeps 1M/12M YoY momentum (`diff12`/`st_diff12`) and immediate cost/weather signals for next-month precision.")
    elif h in (2, 3):
        parts.append("Q1 transition: prunes stale 12M lags (`diff12`/`st_diff12`) where multi-month drift dominates over 1-year point anchors.")
    elif h == 4:
        parts.append("Q2 regime shift: drops noisy short-term clutter and introduces medium-term macro pass-through (`crude_ch3`, `feed_bag_ch6` / `cpi_ch3`) that takes 4–6 months to hit farmgate rates.")
    else:
        parts.append("Long-horizon Q2 stability: relies on structural seasonality (`sin_m`, `cos_m`), dairy margin spread, and macro commodity trends with higher Ridge regularization.")
    if state in ("Tamil Nadu", "Karnataka"):
        parts.append("Pruned via Leave-One-Out ablation to prevent overfitting on smaller/concentrated active units.")
    if added:
        parts.append(f"Added vs N+{h-1}: `{', '.join(added)}`.")
    if removed:
        parts.append(f"Removed vs N+{h-1}: `{', '.join(removed)}`.")
    return " ".join(parts)


@st.cache_data(show_spinner=False)
def load_backtest_summary(state: str, level: str) -> pd.DataFrame:
    meta = PIPELINES[(state, level)]
    p_dir = meta["dir"]
    csv_path = p_dir / meta["backtest_csv"]
    xl_path = p_dir / meta["backtest_report"]

    # Case 1: MH / TS / AP-CC / AP-Dist summary CSV
    df_csv = pd.read_csv(csv_path)
    if {"Model MAE", "Metric"}.issubset(df_csv.columns):
        # TN-CC or AP-CC or AP-Dist
        out = df_csv.rename(columns={
            "Metric": "Horizon",
            "Model MAE": "Model_MAE",
            "Naive Baseline MAE": "Naive_MAE",
            "Gain vs Naive (%)": "Gain_Pct",
            "CEO SLA Target": "Target",
            "Target Status": "Status",
        }).copy()
        out["Milk Type"] = out["Milk Type"].str.upper()
        return out

    if {"6-Batch Weighted MAE", "Model"}.issubset(df_csv.columns):
        # MH-CC, MH-Dist, TS-Dist? Let's check both MH and TS formats
        out = df_csv.rename(columns={
            "Model": "Horizon",
            "6-Batch Weighted MAE": "Model_MAE",
            "Naive (Repeat) MAE": "Naive_MAE",
            "Model Gain over Simple (%)": "Gain_Pct",
            "Target Check": "Status",
        }).copy()
        out["Milk Type"] = out["Milk Type"].str.upper()
        return out

    if {"2025 Holdout Q1 MAE", "Parameters"}.issubset(df_csv.columns):
        # TS-CC summary CSV (wide format: N+1, Q1, Q2)
        rows = []
        sub = df_csv[df_csv["Model"].astype(str).str.contains("Tuned Ridge", case=False)]
        naive_sub = df_csv[df_csv["Model"].astype(str).str.contains("Naive", case=False) & ~df_csv["Model"].astype(str).str.contains("Seasonal", case=False)]
        for _, r in sub.iterrows():
            mt = str(r["Milk Type"]).upper()
            nr = naive_sub[naive_sub["Milk Type"].str.upper() == mt].iloc[0]
            for h_col, m_name, t_col in [("2025 Holdout N+1 MAE", "N+1", None), ("2025 Holdout Q1 MAE", "Q1", "Q1 Target"), ("2025 Holdout Q2 MAE", "Q2", "Q2 Target")]:
                m_val = float(r[h_col])
                n_val = float(nr[h_col])
                gain = (1.0 - m_val / n_val) * 100.0 if n_val > 0 else np.nan
                tgt = 2.0 if (m_name == "N+1" and mt == "COW") else (5.0 if (m_name == "Q1" and mt == "COW") else (8.0 if (m_name == "Q2" and mt == "COW") else np.nan))
                rows.append({
                    "Milk Type": mt, "Horizon": m_name, "Model_MAE": m_val,
                    "Naive_MAE": n_val, "Gain_Pct": round(gain, 1),
                    "Target": tgt, "Status": r["Target Check Status"],
                    "Empirical 80% Residual Margin": r.get("Empirical 80% Residual Margin", np.nan),
                })
        return pd.DataFrame(rows)

    # Case 2: TN-Dist / KA-CC / KA-Dist (Excel Scorecard / Summary_and_Batches)
    xl = pd.ExcelFile(xl_path)
    if "Scorecard" in xl.sheet_names:
        sc = xl.parse("Scorecard")
        sc["Milk Type"] = "COW"
        sc["Horizon"] = sc["Horizon"].replace({"Q1 (N+1..N+3)": "Q1", "Q2 (N+4..N+6)": "Q2"})
        sc = sc.rename(columns={"Gain_vs_Naive_Pct": "Gain_Pct", "CEO_SLA_Target": "Target"})
        return sc
    if "Summary_and_Batches" in xl.sheet_names:
        raw = xl.parse("Summary_and_Batches", header=None)
        # Find header row containing Horizon
        hdr_idx = raw[raw.apply(lambda r: r.astype(str).str.contains("Horizon").any(), axis=1)].index[0]
        tbl = raw.iloc[hdr_idx + 1: hdr_idx + 9, :6].copy()
        tbl.columns = ["Horizon", "Model_MAE", "Naive_MAE", "Gain_Pct", "Target", "Status"]
        tbl["Milk Type"] = "COW"
        tbl["Horizon"] = tbl["Horizon"].replace({"Q1 (N+1..N+3)": "Q1", "Q2 (N+4..N+6)": "Q2"})
        for c in ["Model_MAE", "Naive_MAE", "Gain_Pct"]:
            tbl[c] = pd.to_numeric(tbl[c], errors="coerce")
        return tbl
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_forecast_bundle(state: str, level: str) -> Dict[str, pd.DataFrame]:
    meta = PIPELINES[(state, level)]
    xl = pd.ExcelFile(meta["dir"] / meta["forecast_report"])
    sheets = {s: xl.parse(s) for s in xl.sheet_names}

    # Normalize Quarterly Summary
    q_df = pd.DataFrame()
    for name in ["Quarterly_Summary", "State_Quarterly_Summary", "Quarterly_Projections", "State_Quarterly_Forecast", "State_Summary"]:
        if name in sheets:
            df = sheets[name].copy()
            if name == "State_Summary":
                df = df[df["Horizon"].isin(["Q1", "Q2"])].copy()
                df["Milk Type"] = "COW"
                base_val = float(sheets[name].loc[sheets[name]["Horizon"] == "N+0", "Weighted_Cow_Rate"].iloc[0])
                df = df.rename(columns={"Horizon": "Quarter", "Weighted_Cow_Rate": "Forecast_Rate", "Delta_vs_Jun26": "Delta"})
                df["Baseline_Jun26"] = base_val
                df["Unit"] = "Rs/kg TS"
            else:
                col_map = {}
                for c in df.columns:
                    cl = c.lower().strip()
                    if "milk" in cl:
                        col_map[c] = "Milk Type"
                    elif cl == "quarter":
                        col_map[c] = "Quarter"
                    elif "lower" in cl:
                        col_map[c] = "Lower_80"
                    elif "upper" in cl:
                        col_map[c] = "Upper_80"
                    elif "baseline" in cl or "origin" in cl:
                        col_map[c] = "Baseline_Jun26"
                    elif "forecast rate" in cl or "predicted rate" in cl or "quarter rate" in cl:
                        col_map[c] = "Forecast_Rate"
                    elif "change" in cl or "delta" in cl or "shift" in cl:
                        col_map[c] = "Delta"
                    elif "unit" in cl:
                        col_map[c] = "Unit"
                df = df.rename(columns=col_map)
                df = df.loc[:, ~df.columns.duplicated()].copy()
                if "Milk Type" not in df.columns:
                    df["Milk Type"] = "COW"
                df["Milk Type"] = df["Milk Type"].astype(str).str.upper()
            q_df = df
            break

    # Normalize State Monthly Summary
    m_df = pd.DataFrame()
    for name in ["State_Monthly_Summary", "State_Monthly_Forecast", "State_Summary"]:
        if name in sheets:
            df = sheets[name].copy()
            if name == "State_Summary":
                df = df[df["Horizon"].isin([f"N+{i}" for i in range(1, 7)])].copy()
                df["Milk Type"] = "COW"
                base_val = float(sheets[name].loc[sheets[name]["Horizon"] == "N+0", "Weighted_Cow_Rate"].iloc[0])
                df = df.rename(columns={"Month": "Target_Month", "Weighted_Cow_Rate": "Forecast_Rate", "Delta_vs_Jun26": "Delta"})
                df["Baseline_Jun26"] = base_val
            else:
                col_map = {}
                for c in df.columns:
                    cl = c.lower()
                    if "milk" in cl:
                        col_map[c] = "Milk Type"
                    elif "target month" in cl:
                        col_map[c] = "Target_Month"
                    elif "baseline" in cl or "origin" in cl:
                        col_map[c] = "Baseline_Jun26"
                    elif "forecast rate" in cl or "predicted rate" in cl:
                        col_map[c] = "Forecast_Rate"
                    elif "change" in cl or "delta" in cl:
                        col_map[c] = "Delta"
                    elif "lower" in cl:
                        col_map[c] = "Lower_80"
                    elif "upper" in cl:
                        col_map[c] = "Upper_80"
                df = df.rename(columns=col_map)
                if "Milk Type" not in df.columns:
                    df["Milk Type"] = "COW"
                df["Milk Type"] = df["Milk Type"].astype(str).str.upper()
            m_df = df
            break

    # Unit-level forecast detail
    u_df = pd.DataFrame()
    for name in ["Plant_Level_Forecasts", "Chilling_Centre_Forecasts", "Chilling_Centre_Forecast",
                 "District_Level_Forecasts", "District_Forecasts", "District_Horizon_Detail",
                 "District_Monthly_Forecast", "CC_Horizon_Detail"]:
        if name in sheets:
            df = sheets[name].copy()
            if "Milk Type" not in df.columns:
                df["Milk Type"] = "COW"
            df["Milk Type"] = df["Milk Type"].astype(str).str.upper()
            u_df = df
            break

    return {"quarterly": q_df, "monthly": m_df, "unit": u_df, "raw_sheets": sheets}


@st.cache_data(show_spinner=False)
def load_model_explainability(state: str, level: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    meta = PIPELINES[(state, level)]
    xl = pd.ExcelFile(meta["dir"] / meta["model_report"])
    sheets = {s: xl.parse(s) for s in xl.sheet_names}

    # Overview / R2
    ov = pd.DataFrame()
    for name in ["Horizon_Models_Summary", "Horizon_Specifications", "Model_Overview", "Model_Metadata"]:
        if name in sheets:
            ov = sheets[name].copy()
            if "Milk Type" not in ov.columns:
                ov["Milk Type"] = "COW"
            ov["Milk Type"] = ov["Milk Type"].astype(str).str.upper()
            break

    # Feature Weights
    wt = pd.DataFrame()
    for name in ["Feature_Weights_Detail", "Feature_Weights", "Horizon_Coefficients"]:
        if name in sheets:
            wt = sheets[name].copy()
            if "Milk Type" not in wt.columns:
                wt["Milk Type"] = "COW"
            wt["Milk Type"] = wt["Milk Type"].astype(str).str.upper()
            if "Standardized Beta Weight" in wt.columns:
                wt = wt.rename(columns={"Standardized Beta Weight": "Weight"})
            elif "Coefficient" in wt.columns:
                wt = wt.rename(columns={"Coefficient": "Weight"})
            elif "Std_Coef" in wt.columns:
                wt = wt.rename(columns={"Std_Coef": "Weight"})
            break

    return ov, wt


@st.cache_data(show_spinner=False)
def load_dev_tuning(state: str, level: str) -> Dict[str, pd.DataFrame]:
    meta = PIPELINES[(state, level)]
    xl = pd.ExcelFile(meta["dir"] / meta["dev_report"])
    return {s: xl.parse(s) for s in xl.sheet_names}


@st.cache_data(show_spinner=False)
def load_audit_and_inventory(state: str, level: str) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    meta = PIPELINES[(state, level)]
    audit, inv = {}, {}
    if meta["audit_file"]:
        xl = pd.ExcelFile(meta["dir"] / meta["audit_file"])
        audit = {s: xl.parse(s) for s in xl.sheet_names}
    if meta["inventory_file"]:
        xl = pd.ExcelFile(meta["dir"] / meta["inventory_file"])
        inv = {s: xl.parse(s) for s in xl.sheet_names}
    return audit, inv


@st.cache_data(show_spinner=False)
def load_candidate_features(state: str, level: str) -> List[str]:
    cfg = load_config_module(state, level)
    train_path = getattr(cfg, "CLEAN_TRAIN_FILE", getattr(cfg, "TRAIN_TABLE_CLEAN_CSV", None))
    if train_path is None or not Path(train_path).exists():
        return []
    cols = list(pd.read_csv(train_path, nrows=1).columns)
    meta_cols = {
        "origin", "horizon", "target_month", "plant", "plant_desc", "district",
        "region", "milk_type", "rate_t", "target", "weight", "weight_cow_ts", "weight_buf_fat",
    }
    return [c for c in cols if c.lower() not in meta_cols]


STATE_PRUNING_RATIONALE: Dict[Tuple[str, str], str] = {
    ("Maharashtra", "Chilling Centre"): (
        "Of **44** engineered candidate features, **23** (Cow) / **24** (Buffalo) are active. "
        "Competitor rates (`comp_rate_*`) were excluded due to sparse coverage; raw `feed_bag_price`, `feed_ch3`, `maize_ch3`, `soy_seed_ch3` "
        "were replaced by Samruddhi `feed_bag_ch3/ch6`; `ghee_ch3`/`butter_ch3` are reserved for Buffalo; `spread_st` was rejected in 2024 DEV tuning; "
        "and raw weather (`thi_t`, `humidity`, `windspeed`, `oni_t`) was redundant with seasonal harmonics (`sin_m`, `cos_m`)."
    ),
    ("Maharashtra", "District"): (
        "Of **49** engineered candidate features, **23** (Cow) / **24** (Buffalo) are active—matching the CC feature discipline "
        "to keep 7 Cow districts / 3 Buffalo districts from overfitting on correlated weather/feed/competitor columns."
    ),
    ("Telangana", "Chilling Centre"): (
        "Of **31** engineered candidate features, **26** (Cow) / **25** (Buffalo) are active. "
        "Replaced Maharashtra feed bag with AGMARKNET `feed_ch3` and Hyderabad Nielsen demand (`nielsen_curd_ch3`, `nielsen_bev_ch3`, `nielsen_paneer_ch3`); "
        "excluded redundant raw price levels and sparse auxiliary series."
    ),
    ("Telangana", "District"): (
        "Of **37** engineered candidate features, **28** (Cow) / **27** (Buffalo) are active. "
        "Retains NASA POWER weather (`avg_temp`, `thi`) + Hyderabad Nielsen demand, while pruning collinear lags and raw levels for the 2 active districts."
    ),
    ("Tamil Nadu", "Chilling Centre"): (
        "Of **54** engineered candidate features, **35** (Q1) and **29** (Q2) are active (**39** unique). "
        "Validated via zero-leakage DEV + Walk-Forward ablation: Q1 prunes noisy `st_diff6`, `dist_diff3`, `reg_diff3`, `ema6_gap`, `price_accel`, `buffalo_share`; "
        "Q2 further prunes short-term noise (`st_diff6/12`, `spread_dist`, `butter_ch3`, `festive_demand_flag`, `crash_share`)."
    ),
    ("Tamil Nadu", "District"): (
        "Of **48** engineered candidate features, **30** (Q1) and **23** (Q2) are active (**34** unique). "
        "Pruned via Leave-One-Out ablation on DEV & Holdout across 10 active districts to remove collinear momentum and weather clutter."
    ),
    ("Karnataka", "Chilling Centre"): (
        "Of **48** engineered candidate features, only **16** (Q1) and **16** (Q2) are active (**21** unique). "
        "With only **2 active plants** (`Channarayapatna` & `Malavalli`, ~235–265 training rows), keeping all 48 features causes severe overfitting—so "
        "a DEV tournament + Leave-One-Out ablation selected the 16 highest-signal features with `Alpha=100`."
    ),
    ("Karnataka", "District"): (
        "Of **46** engineered candidate features, only **16** (Q1) and **16** (Q2) are active (**21** unique). "
        "Same compact high-signal pruning as Karnataka CC because only **2 active districts** (`Hassan` & `Mandya`, ~190–210 training rows) remain."
    ),
    ("Andhra Pradesh", "Chilling Centre"): (
        "Of **42** engineered candidate features, **28** (Cow) / **28** (Buffalo) are active. "
        "Integrates Vijayawada/Vizag Nielsen retail demand, `feed_ch3`, `buffalo_share`, `spread_dist`, and `dist_diff3` while dropping redundant raw weather/macro levels."
    ),
    ("Andhra Pradesh", "District"): (
        "Of **58** engineered candidate features, **36** (Cow) / **36** (Buffalo) are active. "
        "Q1 adds short-term regional momentum (`reg_diff1/3`), `ema6_gap`, and `ly_h_delta`; Q2 prunes short-term clutter down to 21 structural/seasonal features for Cow."
    ),
}
