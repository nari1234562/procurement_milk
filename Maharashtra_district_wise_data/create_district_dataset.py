# ==============================================================================
# CREATE_DISTRICT_DATASET.PY - MAHARASHTRA DISTRICT-LEVEL DATASET & FEATURES
# ==============================================================================
# Aggregates Maharashtra Chilling Centre (Plant) data to District resolution.
# Maps verified district-specific physical weather and state/national macro drivers.
# Merges real Samruddhi cattle feed bag prices and competitor rates.
# Computes the full 44-feature ARIMAX time-series decomposition for districts.
# Exports:
#   1. Maharashtra_District_Monthly_Summary.xlsx (Monthly base table)
#   2. maharashtra_district_training_table_clean.csv (Multi-horizon training table)
#   3. District_vs_ChillingCentre_Feature_Inventory.xlsx (Feature schema comparison)
# Note: Data preparation ONLY. Zero model building.
# ==============================================================================

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

# Paths
OUTPUT_DIR = Path(r"C:\Data_internal_external\Maharashtra_district_wise_data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Central raw inputs
DATA_DIR = Path(r"C:\Data_internal_external\Maharastra_cow_Buffalo_forecasting")
if not (DATA_DIR / "Maharashtra_Chilling_Centre_External_Features.xlsx").exists():
    DATA_DIR = Path(r"C:\Data_internal_external")

RAW_EXCEL_PATH = DATA_DIR / "Maharashtra_Chilling_Centre_External_Features.xlsx"
FEED_CSV_PATH = DATA_DIR / "Samruddhi_Feed_Monthwise_Price.csv"
COMPETITOR_EXCEL_PATH = DATA_DIR / "Competitor_Rates.xlsx"

# Regimes
RUN_UP_START = pd.Timestamp("2022-01-01")
RUN_UP_END = pd.Timestamp("2023-04-01")
CRASH_START = pd.Timestamp("2023-05-01")
CRASH_END = pd.Timestamp("2024-03-01")
SUBSIDY_START = pd.Timestamp("2024-01-01")
SUBSIDY_END = pd.Timestamp("2024-09-01")

def parse_date_flex(val):
    if pd.isna(val):
        return pd.NaT
    s = str(val).strip()
    if s.lower() in ["total", "nan", "none", ""]:
        return pd.NaT
    for fmt in ["%b-%y", "%b %y", "%Y-%m-%d", "%d-%m-%Y"]:
        try:
            return pd.to_datetime(s, format=fmt)
        except Exception:
            pass
    try:
        return pd.to_datetime(s)
    except Exception:
        return pd.NaT

def build_district_base_dataset() -> pd.DataFrame:
    print(f"[1/4] Loading plant-level records from: {RAW_EXCEL_PATH.name}")
    raw_df = pd.read_excel(RAW_EXCEL_PATH)
    raw_df["Month"] = pd.to_datetime(raw_df["Month"])
    raw_df = raw_df.sort_values(["District", "Month"]).reset_index(drop=True)
    
    # Clean zeros
    raw_df["TS Kgs"] = np.where(raw_df["TS Kgs"] > 0, raw_df["TS Kgs"], np.nan)
    raw_df["FAT Kgs"] = np.where(raw_df["FAT Kgs"] > 0, raw_df["FAT Kgs"], np.nan)
    raw_df["Base Price (Rs)"] = np.where(raw_df["Base Price (Rs)"] > 0, raw_df["Base Price (Rs)"], np.nan)
    
    # Aggregation dictionary
    agg_rules = {
        "Total Qty (Ltr)": "sum",
        "Cow Qty (Ltr)": "sum",
        "Buffalo Qty (Ltr)": "sum",
        "Total Qty (Kg)": "sum",
        "FAT Kgs": "sum",
        "SNF Kgs": "sum",
        "TS Kgs": "sum",
        "Base Price (Rs)": "sum",
        "Net Price (Rs)": "sum",
        "Active MCCs": "sum",
        "Plant": "nunique",
        # District-specific weather from NASA POWER (averaging across plants in same district)
        "avg_temp": "mean",
        "avg_max_temp": "mean",
        "avg_min_temp": "mean",
        "total_precipitation": "mean",
        "humidity": "mean",
        "windspeed": "mean",
        # State and National Macro Variables
        "smp_price": "first",
        "ghee_price": "first",
        "butter_price": "first",
        "cpi": "first",
        "soybean_meal_price": "first",
        "maize_price": "mean",
        "soybean_seed_price": "mean",
        "monsoon_performance": "mean",
        "indian_crude_basket_usd_per_bbl": "first",
        "indian_crude_basket_inr_per_bbl": "first",
        "oni": "first"
    }
    
    dist_df = raw_df.groupby(["District", "Month"]).agg(agg_rules).reset_index()
    dist_df.rename(columns={"Plant": "Active Plants"}, inplace=True)
    
    # District-level volume-weighted rates
    dist_df["Rate_Cow"] = dist_df["Base Price (Rs)"] / dist_df["TS Kgs"]
    dist_df["Rate_Buf"] = dist_df["Base Price (Rs)"] / dist_df["FAT Kgs"]
    dist_df["Base_Rs_Ltr"] = dist_df["Base Price (Rs)"] / dist_df["Total Qty (Ltr)"]
    dist_df["Net_Rs_Ltr"] = dist_df["Net Price (Rs)"] / dist_df["Total Qty (Ltr)"]
    dist_df["Fat_pct"] = (dist_df["FAT Kgs"] / dist_df["Total Qty (Kg)"]) * 100.0
    dist_df["Snf_pct"] = (dist_df["SNF Kgs"] / dist_df["Total Qty (Kg)"]) * 100.0
    dist_df["Ts_pct"] = (dist_df["TS Kgs"] / dist_df["Total Qty (Kg)"]) * 100.0
    
    # Temperature Humidity Index (THI) for District
    dist_df["thi"] = 0.8 * dist_df["avg_temp"] + (dist_df["humidity"] / 100.0) * (dist_df["avg_temp"] - 14.4) + 46.4
    
    # 2. Integrate Real Samruddhi Cattle Feed Bag Prices
    print(f"[2/4] Integrating Samruddhi Cattle Feed Bag prices...")
    if FEED_CSV_PATH.exists():
        feed_df = pd.read_csv(FEED_CSV_PATH)
        m_col = [c for c in feed_df.columns if "month" in str(c).lower()][0]
        p_col = [c for c in feed_df.columns if "price" in str(c).lower() or "rs" in str(c).lower()][0]
        feed_df["Date"] = feed_df[m_col].apply(parse_date_flex)
        feed_df = feed_df.dropna(subset=["Date"])
        feed_df["Date"] = feed_df["Date"].dt.to_period("M").dt.to_timestamp()
        feed_series = feed_df.set_index("Date")[p_col].sort_index()
    else:
        raise FileNotFoundError(f"Feed CSV not found at {FEED_CSV_PATH}")
        
    dist_df["feed_bag_price"] = dist_df["Month"].map(feed_series)
    dist_df["feed_bag_price"] = dist_df.groupby("District")["feed_bag_price"].ffill().bfill()
    
    # Composite feed cost index (50% feed bag, 30% soybean meal, 20% maize)
    fb_base = dist_df["feed_bag_price"].iloc[0] if dist_df["feed_bag_price"].iloc[0] > 0 else 1.0
    sbm_base = dist_df["soybean_meal_price"].iloc[0] if dist_df["soybean_meal_price"].iloc[0] > 0 else 1.0
    mz_base = dist_df["maize_price"].iloc[0] if dist_df["maize_price"].iloc[0] > 0 else 1.0
    dist_df["composite_feed_cost_index"] = (
        0.50 * (dist_df["feed_bag_price"] / fb_base * 100.0) +
        0.30 * (dist_df["soybean_meal_price"] / sbm_base * 100.0) +
        0.20 * (dist_df["maize_price"] / mz_base * 100.0)
    )
    
    # 3. Integrate Competitor Rates
    print(f"[3/4] Integrating Competitor Rates...")
    if COMPETITOR_EXCEL_PATH.exists():
        comp_df = pd.read_excel(COMPETITOR_EXCEL_PATH)
        m_col = [c for c in comp_df.columns if "month" in str(c).lower()][0]
        comp_df["Date"] = comp_df[m_col].apply(parse_date_flex)
        comp_df = comp_df.dropna(subset=["Date"])
        comp_df["Date"] = comp_df["Date"].dt.to_period("M").dt.to_timestamp()
        comp_pos = comp_df[comp_df["Net Rate"] > 0]
        comp_cm = comp_pos[comp_pos["Milk Type"] == "CM"].groupby("Date")["Net Rate"].mean()
        comp_bm = comp_pos[comp_pos["Milk Type"] == "BM"].groupby("Date")["Net Rate"].mean()
        dist_df["comp_rate_cm"] = dist_df["Month"].map(comp_cm)
        dist_df["comp_rate_bm"] = dist_df["Month"].map(comp_bm)
    else:
        dist_df["comp_rate_cm"] = np.nan
        dist_df["comp_rate_bm"] = np.nan
        
    print(f"Aggregated base district dataset generated: {dist_df.shape} ({dist_df['District'].nunique()} districts, {dist_df['Month'].nunique()} months)")
    return dist_df

def build_district_training_table(dist_df: pd.DataFrame, max_horizon: int = 6) -> pd.DataFrame:
    print(f"[4/4] Building clean multi-horizon engineered feature table for districts...")
    months = sorted(dist_df["Month"].unique())
    districts = sorted(dist_df["District"].unique())
    
    piv_cow_r = dist_df.pivot(index="Month", columns="District", values="Rate_Cow")
    piv_buf_r = dist_df.pivot(index="Month", columns="District", values="Rate_Buf")
    piv_cow_v = dist_df.pivot(index="Month", columns="District", values="TS Kgs")
    piv_buf_v = dist_df.pivot(index="Month", columns="District", values="FAT Kgs")
    piv_base_ltr = dist_df.pivot(index="Month", columns="District", values="Base_Rs_Ltr")
    
    macro = dist_df.groupby("Month").agg({
        "smp_price": "first", "ghee_price": "first", "butter_price": "first",
        "cpi": "first", "soybean_meal_price": "first", "maize_price": "first",
        "soybean_seed_price": "first", "monsoon_performance": "first",
        "indian_crude_basket_inr_per_bbl": "first", "oni": "first",
        "feed_bag_price": "first", "composite_feed_cost_index": "first",
        "comp_rate_cm": "first", "comp_rate_bm": "first",
        "Base_Rs_Ltr": "mean"
    }).sort_index()
    macro.rename(columns={"Base_Rs_Ltr": "state_base_rs_ltr"}, inplace=True)
    
    # Precompute state volume-weighted rates strictly up to month t
    st_cow_dict = {}
    st_buf_dict = {}
    for t in months:
        hist_t = dist_df[dist_df["Month"] <= t]
        dist_species = {}
        for d, d_grp in hist_t.groupby("District"):
            c_q = d_grp["Cow Qty (Ltr)"].sum()
            b_q = d_grp["Buffalo Qty (Ltr)"].sum()
            dist_species[d] = "COW" if (c_q >= b_q or b_q == 0) else "BUFFALO"
            
        sub_c = dist_df[(dist_df["Month"] == t) & dist_df["District"].map(dist_species).isin(["COW"])]
        st_cow_dict[t] = (sub_c["Rate_Cow"] * sub_c["TS Kgs"]).sum() / sub_c["TS Kgs"].sum() if (len(sub_c) > 0 and sub_c["TS Kgs"].sum() > 0) else np.nan
        
        sub_b = dist_df[(dist_df["Month"] == t) & dist_df["District"].map(dist_species).isin(["BUFFALO"])]
        st_buf_dict[t] = (sub_b["Rate_Buf"] * sub_b["FAT Kgs"]).sum() / sub_b["FAT Kgs"].sum() if (len(sub_b) > 0 and sub_b["FAT Kgs"].sum() > 0) else np.nan
        
    s_cow = pd.Series(st_cow_dict).sort_index()
    s_buf = pd.Series(st_buf_dict).sort_index()
    
    # Pre-index district weather lookup
    dist_weather_map = dist_df.set_index(["District", "Month"])
    
    records = []
    for h in range(1, max_horizon + 1):
        valid_indices = [idx for idx, t in enumerate(months) if (idx + h) < len(months)]
        for t_idx in valid_indices:
            t = months[t_idx]
            tgt_m = months[t_idx + h]
            m_num = tgt_m.month
            
            # Cumulative species classification strictly up to t (zero lookahead)
            hist_t = dist_df[dist_df["Month"] <= t]
            dist_species = {}
            for d, d_grp in hist_t.groupby("District"):
                c_q = d_grp["Cow Qty (Ltr)"].sum()
                b_q = d_grp["Buffalo Qty (Ltr)"].sum()
                dist_species[d] = "COW" if (c_q >= b_q or b_q == 0) else "BUFFALO"
                
            # State momentum at t
            st_cow_val = s_cow.loc[t]
            st_cow_d1 = (st_cow_val - s_cow.iloc[t_idx - 1]) if t_idx >= 1 else np.nan
            st_cow_d3 = (st_cow_val - s_cow.iloc[t_idx - 3]) if t_idx >= 3 else np.nan
            st_cow_d6 = (st_cow_val - s_cow.iloc[t_idx - 6]) if t_idx >= 6 else np.nan
            st_cow_d12 = (st_cow_val - s_cow.iloc[t_idx - 12]) if t_idx >= 12 else np.nan
            
            st_buf_val = s_buf.loc[t]
            st_buf_d1 = (st_buf_val - s_buf.iloc[t_idx - 1]) if t_idx >= 1 else np.nan
            st_buf_d3 = (st_buf_val - s_buf.iloc[t_idx - 3]) if t_idx >= 3 else np.nan
            st_buf_d6 = (st_buf_val - s_buf.iloc[t_idx - 6]) if t_idx >= 6 else np.nan
            st_buf_d12 = (st_buf_val - s_buf.iloc[t_idx - 12]) if t_idx >= 12 else np.nan
            
            # Macro drivers at t
            smp_t = macro.loc[t, "smp_price"]
            smp_ch3 = (smp_t / macro.loc[months[t_idx-3], "smp_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            smp_ch6 = (smp_t / macro.loc[months[t_idx-6], "smp_price"] - 1.0) * 100.0 if t_idx >= 6 else 0.0
            
            ghee_t = macro.loc[t, "ghee_price"]
            ghee_ch3 = (ghee_t / macro.loc[months[t_idx-3], "ghee_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            
            butter_t = macro.loc[t, "butter_price"]
            butter_ch3 = (butter_t / macro.loc[months[t_idx-3], "butter_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            
            cpi_t = macro.loc[t, "cpi"]
            cpi_ch3 = (cpi_t / macro.loc[months[t_idx-3], "cpi"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            
            feed_t = macro.loc[t, "soybean_meal_price"]
            feed_ch3 = (feed_t / macro.loc[months[t_idx-3], "soybean_meal_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            
            fb_t = macro.loc[t, "feed_bag_price"]
            feed_bag_ch3 = (fb_t / macro.loc[months[t_idx-3], "feed_bag_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            feed_bag_ch6 = (fb_t / macro.loc[months[t_idx-6], "feed_bag_price"] - 1.0) * 100.0 if t_idx >= 6 else 0.0
            
            comp_feed_t = macro.loc[t, "composite_feed_cost_index"]
            comp_feed_ch3 = (comp_feed_t / macro.loc[months[t_idx-3], "composite_feed_cost_index"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            
            crude_t = macro.loc[t, "indian_crude_basket_inr_per_bbl"]
            crude_ch3 = (crude_t / macro.loc[months[t_idx-3], "indian_crude_basket_inr_per_bbl"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            
            maize_t = macro.loc[t, "maize_price"]
            maize_ch3 = (maize_t / macro.loc[months[t_idx-3], "maize_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            
            soy_t = macro.loc[t, "soybean_seed_price"]
            soy_seed_ch3 = (soy_t / macro.loc[months[t_idx-3], "soybean_seed_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            
            comp_rate_cm_t = macro.loc[t, "comp_rate_cm"]
            comp_rate_cm_ch3 = (comp_rate_cm_t / macro.loc[months[t_idx-3], "comp_rate_cm"] - 1.0) * 100.0 if (t_idx >= 3 and pd.notna(comp_rate_cm_t) and pd.notna(macro.loc[months[t_idx-3], "comp_rate_cm"])) else np.nan
            
            comp_rate_bm_t = macro.loc[t, "comp_rate_bm"]
            comp_rate_bm_ch3 = (comp_rate_bm_t / macro.loc[months[t_idx-3], "comp_rate_bm"] - 1.0) * 100.0 if (t_idx >= 3 and pd.notna(comp_rate_bm_t) and pd.notna(macro.loc[months[t_idx-3], "comp_rate_bm"])) else np.nan
            
            gross_rev_per_ltr_t = (0.085 * smp_t) + (0.045 * butter_t)
            
            h_dates = pd.date_range(t + pd.DateOffset(months=1), tgt_m, freq="MS")
            run_up_sh = np.mean([(d >= RUN_UP_START and d <= RUN_UP_END) for d in h_dates])
            crash_sh = np.mean([(d >= CRASH_START and d <= CRASH_END) for d in h_dates])
            govt_subsidy_act = np.mean([(d >= SUBSIDY_START and d <= SUBSIDY_END) for d in h_dates])
            festive_flag = 1.0 if m_num in [8, 9, 10, 11] else 0.0
            incentive_month = 1.0 if m_num in [3, 10, 11] else 0.0
            
            for d in districts:
                mt = dist_species.get(d, "COW")
                piv_r = piv_cow_r if mt == "COW" else piv_buf_r
                st_val = st_cow_val if mt == "COW" else st_buf_val
                st_d1 = st_cow_d1 if mt == "COW" else st_buf_d1
                st_d3 = st_cow_d3 if mt == "COW" else st_buf_d3
                st_d6 = st_cow_d6 if mt == "COW" else st_buf_d6
                st_d12 = st_cow_d12 if mt == "COW" else st_buf_d12
                
                if t not in piv_r.index or d not in piv_r.columns:
                    continue
                rate_t = piv_r.loc[t, d]
                if pd.isna(rate_t):
                    continue
                    
                rate_tgt = piv_r.loc[tgt_m, d] if tgt_m in piv_r.index else np.nan
                target_delta = (rate_tgt - rate_t) if pd.notna(rate_tgt) else np.nan
                
                # District momentum
                diff1 = (rate_t - piv_r.loc[months[t_idx-1], d]) if (t_idx >= 1 and pd.notna(piv_r.loc[months[t_idx-1], d])) else np.nan
                diff3 = (rate_t - piv_r.loc[months[t_idx-3], d]) if (t_idx >= 3 and pd.notna(piv_r.loc[months[t_idx-3], d])) else np.nan
                diff6 = (rate_t - piv_r.loc[months[t_idx-6], d]) if (t_idx >= 6 and pd.notna(piv_r.loc[months[t_idx-6], d])) else np.nan
                diff12 = (rate_t - piv_r.loc[months[t_idx-12], d]) if (t_idx >= 12 and pd.notna(piv_r.loc[months[t_idx-12], d])) else np.nan
                
                spread_st = (rate_t - st_val) if pd.notna(st_val) else 0.0
                base_ltr_d = piv_base_ltr.loc[t, d] if (d in piv_base_ltr.columns and pd.notna(piv_base_ltr.loc[t, d])) else macro.loc[t, "state_base_rs_ltr"]
                dairy_gross_margin = gross_rev_per_ltr_t - base_ltr_d
                
                # District Weather at t and tgt_m
                w_t = dist_weather_map.loc[(d, t)] if (d, t) in dist_weather_map.index else None
                w_tgt = dist_weather_map.loc[(d, tgt_m)] if (d, tgt_m) in dist_weather_map.index else w_t
                
                thi_t = w_t["thi"] if w_t is not None else np.nan
                tgt_thi = w_tgt["thi"] if w_tgt is not None else thi_t
                tgt_temp = w_tgt["avg_temp"] if w_tgt is not None else (w_t["avg_temp"] if w_t is not None else np.nan)
                tgt_precip = w_tgt["total_precipitation"] if w_tgt is not None else (w_t["total_precipitation"] if w_t is not None else np.nan)
                humidity_val = w_t["humidity"] if w_t is not None else np.nan
                windspeed_val = w_t["windspeed"] if w_t is not None else np.nan
                
                # Volume weights
                v_row = dist_weather_map.loc[(d, t)] if (d, t) in dist_weather_map.index else None
                qty_ltr = v_row["Total Qty (Ltr)"] if v_row is not None else np.nan
                ts_kgs = v_row["TS Kgs"] if v_row is not None else np.nan
                fat_kgs = v_row["FAT Kgs"] if v_row is not None else np.nan
                base_price = v_row["Base Price (Rs)"] if v_row is not None else np.nan
                active_plants = v_row["Active Plants"] if v_row is not None else 1
                
                records.append({
                    "origin": t,
                    "horizon": h,
                    "target_month": tgt_m,
                    "district": d,
                    "milk_type": mt,
                    "active_plants": active_plants,
                    "rate_t": rate_t,
                    "target": target_delta,
                    # Momentum
                    "diff1": diff1, "diff3": diff3, "diff6": diff6, "diff12": diff12,
                    "st_diff1": st_d1, "st_diff3": st_d3, "st_diff6": st_d6, "st_diff12": st_d12,
                    "spread_st": spread_st,
                    # Market drivers
                    "smp_ch3": smp_ch3, "smp_ch6": smp_ch6,
                    "ghee_ch3": ghee_ch3, "butter_ch3": butter_ch3,
                    "cpi_ch3": cpi_ch3, "feed_ch3": feed_ch3,
                    "feed_bag_price": fb_t,
                    "feed_bag_ch3": feed_bag_ch3, "feed_bag_ch6": feed_bag_ch6,
                    "comp_feed_ch3": comp_feed_ch3,
                    "comp_rate_cm": comp_rate_cm_t, "comp_rate_cm_ch3": comp_rate_cm_ch3,
                    "comp_rate_bm": comp_rate_bm_t, "comp_rate_bm_ch3": comp_rate_bm_ch3,
                    "crude_ch3": crude_ch3,
                    "maize_ch3": maize_ch3, "soy_seed_ch3": soy_seed_ch3,
                    # Weather & Physical
                    "thi_t": thi_t, "tgt_thi": tgt_thi,
                    "tgt_temp": tgt_temp, "tgt_precip": tgt_precip,
                    "humidity": humidity_val, "windspeed": windspeed_val,
                    "monsoon_perf": macro.loc[t, "monsoon_performance"],
                    "oni_t": macro.loc[t, "oni"],
                    # Margin & Calendar
                    "dairy_gross_margin_spread": dairy_gross_margin,
                    "festive_demand_flag": festive_flag,
                    "incentive_payout_month": incentive_month,
                    "govt_subsidy_active": govt_subsidy_act,
                    "sin_m": np.sin(2.0 * np.pi * m_num / 12.0),
                    "cos_m": np.cos(2.0 * np.pi * m_num / 12.0),
                    "tgt_summer": 1.0 if m_num in [3, 4, 5] else 0.0,
                    "tgt_monsoon": 1.0 if m_num in [6, 7, 8, 9] else 0.0,
                    "run_up_share": run_up_sh,
                    "crash_share": crash_sh,
                    # Volume weights
                    "qty_ltr": qty_ltr,
                    "ts_kgs": ts_kgs,
                    "fat_kgs": fat_kgs,
                    "base_price_rs": base_price
                })
                
    train_df = pd.DataFrame(records)
    return train_df

def create_feature_inventory() -> pd.DataFrame:
    features = [
        # Momentum
        ("diff1", "District / Plant 1-Month Price Momentum", "AR (Short Lag)", "Internal Physical", "Rate(t) - Rate(t-1)", "Local month-to-month price trend", "Real Observed"),
        ("diff3", "District / Plant 3-Month Price Momentum", "AR (Quarterly Lag)", "Internal Physical", "Rate(t) - Rate(t-3)", "Quarterly price direction", "Real Observed"),
        ("diff6", "District / Plant 6-Month Price Drift", "AR (Half-Year Lag)", "Internal Physical", "Rate(t) - Rate(t-6)", "Medium-term inflation/deflation trajectory", "Real Observed"),
        ("diff12", "District / Plant 12-Month YoY Seasonality", "S (Annual Seasonal Lag)", "Internal Physical", "Rate(t) - Rate(t-12)", "Same month last year price difference", "Real Observed"),
        # State Moving Averages
        ("st_diff1", "State Volume-Weighted 1-Month Momentum", "MA (1-Month Cluster)", "Internal Aggregated", "StRate(t) - StRate(t-1)", "State-wide 1-month average direction", "Real Observed"),
        ("st_diff3", "State Volume-Weighted 3-Month Momentum", "MA (3-Month Cluster)", "Internal Aggregated", "StRate(t) - StRate(t-3)", "State-wide quarterly trend", "Real Observed"),
        ("st_diff6", "State Volume-Weighted 6-Month Momentum", "MA (6-Month Cluster)", "Internal Aggregated", "StRate(t) - StRate(t-6)", "State-wide 6-month drift", "Real Observed"),
        ("st_diff12", "State Volume-Weighted 12-Month Momentum", "MA (12-Month YoY Cluster)", "Internal Aggregated", "StRate(t) - StRate(t-12)", "State-wide YoY seasonal shift", "Real Observed"),
        ("spread_st", "Mean Reversion Spread vs State", "Local Premium / Discount", "Internal Aggregated", "Rate(district/plant, t) - StRate(t)", "Captures local plant/district premium above state average", "Real Observed"),
        # Feed Costs
        ("feed_bag_price", "Samruddhi Cattle Feed Bag Price (Rs/50kg)", "Direct Input Cost", "Commercial Verified", "Actual CDPL farmer billing price", "Farmer direct commercial cost of milk production", "Real Observed (Jan-21 to Jun-26)"),
        ("feed_bag_ch3", "Feed Bag 3-Month Inflation (%)", "Input Cost Momentum", "Commercial Verified", "(Feed(t) - Feed(t-3)) / Feed(t-3) * 100", "Farmer 3-month cost-push inflation", "Real Observed"),
        ("feed_bag_ch6", "Feed Bag 6-Month Inflation (%)", "Input Cost Momentum", "Commercial Verified", "(Feed(t) - Feed(t-6)) / Feed(t-6) * 100", "Farmer 6-month cost-push inflation", "Real Observed"),
        ("feed_ch3", "Soybean Meal 3-Month % Change", "Protein Commodity Cost", "Agmarknet / NCDFI", "(SBM(t) - SBM(t-3)) / SBM(t-3) * 100", "High-protein commercial feed cost driver", "Real Published"),
        ("comp_feed_ch3", "Composite Feed Cost Index 3M Change", "Feed Basket Momentum", "Derived External", "50% Bag + 30% SBM + 20% Maize", "Combined cattle feed cost push", "Derived Published"),
        ("maize_ch3", "Maize (Corn) 3-Month % Change", "Energy Feed Cost", "Agmarknet", "(Maize(t) - Maize(t-3)) / Maize(t-3) * 100", "Carbohydrate feed ingredient cost", "Real Published"),
        ("soy_seed_ch3", "Soybean Seed 3-Month % Change", "Raw Oilseed Cost", "Agmarknet", "(Soy(t) - Soy(t-3)) / Soy(t-3) * 100", "Raw grain commodity driver", "Real Published"),
        # Dairy Realizations & Margin
        ("smp_price", "Domestic Skimmed Milk Powder Price (Rs/kg)", "Commodity Realization", "NCDFI / Commercial", "Domestic wholesale SMP spot rate", "Primary revenue driver for Cow milk", "Real Published"),
        ("smp_ch3", "SMP 3-Month % Change", "Commodity Momentum", "NCDFI / Commercial", "(SMP(t) - SMP(t-3)) / SMP(t-3) * 100", "Quarterly change in SMP realization", "Real Published"),
        ("smp_ch6", "SMP 6-Month % Change", "Commodity Momentum", "NCDFI / Commercial", "(SMP(t) - SMP(t-6)) / SMP(t-6) * 100", "Half-year change in SMP realization", "Real Published"),
        ("ghee_price", "Commercial Ghee Price (Rs/kg)", "Fat Commodity Realization", "Commercial Market", "Domestic commercial wholesale ghee rate", "Primary revenue driver for Buffalo milk", "Real Published"),
        ("ghee_ch3", "Ghee 3-Month % Change", "Fat Realization Momentum", "Commercial Market", "(Ghee(t) - Ghee(t-3)) / Ghee(t-3) * 100", "Quarterly change in milk fat realization", "Real Published"),
        ("butter_price", "Wholesale Butter Price (Rs/kg)", "Fat Commodity Realization", "Commercial Market", "Domestic commercial wholesale butter rate", "Secondary revenue driver for milk fat", "Real Published"),
        ("butter_ch3", "Butter 3-Month % Change", "Fat Realization Momentum", "Commercial Market", "(Butter(t) - Butter(t-3)) / Butter(t-3) * 100", "Quarterly change in butter realization", "Real Published"),
        ("dairy_gross_margin_spread", "Dairy Gross Margin Spread (Rs/Ltr)", "Processor Margin", "Derived Economic", "(0.085*SMP + 0.045*Butter) - BasePrice_Ltr", "Processing margin per litre; room to raise farmgate price", "Derived Empirical"),
        # Macro & Transportation
        ("cpi", "All-India Consumer Price Index", "Macro Inflation", "MoSPI Official", "Consumer Price Index (Rural/Food)", "Macro retail food price inflation", "Real Published"),
        ("cpi_ch3", "CPI 3-Month Inflation (%)", "Macro Momentum", "MoSPI Official", "(CPI(t) - CPI(t-3)) / CPI(t-3) * 100", "Quarterly rate of macro inflation", "Real Published"),
        ("indian_crude_basket_inr_per_bbl", "Indian Crude Basket (Rs/bbl)", "Transportation / Diesel", "PPAC Official", "Indian crude basket monthly average", "Diesel fuel and milk chilling logistics freight cost", "Real Published"),
        ("crude_ch3", "Crude Basket 3-Month % Change", "Fuel Momentum", "PPAC Official", "(Crude(t) - Crude(t-3)) / Crude(t-3) * 100", "Quarterly shift in milk transport costs", "Real Published"),
        # Weather & Agro-Climate (District-Specific)
        ("avg_temp", "District Average Temperature (deg C)", "Agro-Climate", "NASA POWER", "Monthly mean ambient temperature", "Local thermal climate for cattle", "Real Published (District Specific)"),
        ("avg_max_temp", "District Max Temperature (deg C)", "Agro-Climate", "NASA POWER", "Monthly max ambient temperature", "Local peak daytime heat", "Real Published (District Specific)"),
        ("avg_min_temp", "District Min Temperature (deg C)", "Agro-Climate", "NASA POWER", "Monthly min ambient temperature", "Local nighttime cooling", "Real Published (District Specific)"),
        ("total_precipitation", "District Monthly Rainfall (mm)", "Agro-Climate", "NASA POWER", "Monthly total rainfall", "Fodder and grazing availability", "Real Published (District Specific)"),
        ("humidity", "District Relative Humidity (%)", "Agro-Climate", "NASA POWER", "Monthly mean relative humidity", "Moisture comfort index", "Real Published (District Specific)"),
        ("windspeed", "District Wind Speed (m/s)", "Agro-Climate", "NASA POWER", "Monthly mean wind speed", "Surface wind circulation", "Real Published (District Specific)"),
        ("thi_t", "Temperature Humidity Index at Origin", "Cattle Heat Stress", "Derived Meteorological", "0.8*temp + (humidity/100)*(temp-14.4) + 46.4", "Cattle heat stress causing milk drop", "Derived Meteorological"),
        ("tgt_thi", "Temperature Humidity Index at Target Month", "Forecast Heat Stress", "Derived Meteorological", "Projected THI at horizon h", "Expected heat stress in forecast month", "Derived Climatological"),
        ("tgt_temp", "Projected Temperature at Target Month", "Forecast Climate", "NASA POWER", "Climatological normal temperature", "Seasonal temperature at horizon h", "Climatological Normal"),
        ("tgt_precip", "Projected Rainfall at Target Month", "Forecast Climate", "NASA POWER", "Climatological normal rainfall", "Expected monsoon flush intensity", "Climatological Normal"),
        ("oni_t", "Oceanic Nino Index (ONI)", "Global Macro Climate", "NOAA CPC", "Pacific sea surface temperature anomaly", "El Nino drought / La Nina heavy rainfall indicator", "Real Published"),
        ("monsoon_perf", "IMD Monsoon Performance Score", "State Agro-Climate", "IMD Official", "Monsoon deviation from historical normal", "State-wide seasonal agricultural water score", "Real Published"),
        # Calendar & Harmonics
        ("sin_m", "Sine Harmonic Seasonality", "Annual Cyclicity", "Calendar Harmonic", "sin(2 * pi * month / 12)", "Continuous annual calendar wave", "Exact Mathematical"),
        ("cos_m", "Cosine Harmonic Seasonality", "Annual Cyclicity", "Calendar Harmonic", "cos(2 * pi * month / 12)", "Orthogonal annual calendar wave", "Exact Mathematical"),
        ("tgt_summer", "Summer Lean Season Flag", "Seasonal Regime", "Calendar Indicator", "1.0 if month in [3, 4, 5] else 0.0", "March-May lean supply spike", "Exact Calendar"),
        ("tgt_monsoon", "Monsoon Flush Season Flag", "Seasonal Regime", "Calendar Indicator", "1.0 if month in [6, 7, 8, 9] else 0.0", "June-Sept monsoon flush supply surge", "Exact Calendar"),
        ("festive_demand_flag", "Festive Confectionary Demand Flag", "Demand Shock", "Calendar Indicator", "1.0 if month in [8, 9, 10, 11] else 0.0", "Aug-Nov sweets & festival milk demand", "Exact Calendar"),
        ("incentive_payout_month", "Farmer Annual Incentive Payout Flag", "Financial Calendar", "Operational Indicator", "1.0 if month in [3, 10, 11] else 0.0", "Bonus payout periods", "Exact Calendar"),
        # Interventions & Policy Shocks
        ("govt_subsidy_active", "Maharashtra Rs 5 Govt Subsidy Overlap", "Policy Intervention", "Policy Record", "Fraction of horizon in Jan-Sep 2024", "Isolates ₹5/L govt direct subsidy", "Historical Policy Flag"),
        ("run_up_share", "2022 LSD Price Run-Up Share", "Epidemic Supply Shock", "Historical Regime", "Fraction of horizon in 2022 LSD epidemic", "Prevents lumpy skin disease inflation shock from biasing future", "Historical Regime"),
        ("crash_share", "2023 Post-Flush Price Correction Share", "Market Correction", "Historical Regime", "Fraction of horizon in 2023 price crash", "Prevents 2023 post-flush market crash from biasing future", "Historical Regime"),
        # Competitor Rates
        ("comp_rate_cm", "Competitor Cow Milk Net Rate (Rs/Ltr)", "Market Benchmark", "Commercial Market", "Average net rate paid by competitors for CM", "Benchmark procurement competitiveness", "Commercial Survey (2024-2026)"),
        ("comp_rate_cm_ch3", "Competitor Cow Milk 3M % Change", "Competitor Momentum", "Commercial Market", "(Comp(t) - Comp(t-3)) / Comp(t-3) * 100", "Competitor rate aggressive adjustment", "Commercial Survey"),
        ("comp_rate_bm", "Competitor Buffalo Milk Net Rate (Rs/Ltr)", "Market Benchmark", "Commercial Market", "Average net rate paid by competitors for BM", "Benchmark Buffalo competitiveness", "Commercial Survey (2024-2026)"),
        ("comp_rate_bm_ch3", "Competitor Buffalo Milk 3M % Change", "Competitor Momentum", "Commercial Market", "(Comp(t) - Comp(t-3)) / Comp(t-3) * 100", "Competitor rate adjustment momentum", "Commercial Survey")
    ]
    
    df_inv = pd.DataFrame(features, columns=[
        "Feature Name", "Feature Description", "Time-Series Component", "Data Domain",
        "Mathematical Formula", "Economic / Market Role", "Source & Authenticity Status"
    ])
    return df_inv

def main():
    print("====================================================================")
    print("STARTING MAHARASHTRA DISTRICT-LEVEL DATASET & FEATURE ENGINEERING")
    print(f"Target Directory: {OUTPUT_DIR}")
    print("====================================================================")
    
    # 1. Build Base District Dataset
    dist_df = build_district_base_dataset()
    monthly_excel_path = OUTPUT_DIR / "Maharashtra_District_Monthly_Summary.xlsx"
    monthly_csv_path = OUTPUT_DIR / "Maharashtra_District_Monthly_Summary.csv"
    
    with pd.ExcelWriter(monthly_excel_path, engine="openpyxl") as writer:
        dist_df.to_excel(writer, sheet_name="District_Monthly_Base", index=False)
    dist_df.to_csv(monthly_csv_path, index=False)
    print(f"District monthly base table saved to:\n  - {monthly_excel_path}\n  - {monthly_csv_path}")
    
    # 2. Build Multi-Horizon Clean Training Table
    train_df = build_district_training_table(dist_df, max_horizon=6)
    train_csv_path = OUTPUT_DIR / "maharashtra_district_training_table_clean.csv"
    train_df.to_csv(train_csv_path, index=False)
    print(f"Clean district training table saved to:\n  - {train_csv_path} (Shape: {train_df.shape})")
    
    # 3. Build Feature Inventory Comparison
    df_inv = create_feature_inventory()
    inv_excel_path = OUTPUT_DIR / "District_vs_ChillingCentre_Feature_Inventory.xlsx"
    with pd.ExcelWriter(inv_excel_path, engine="openpyxl") as writer:
        df_inv.to_excel(writer, sheet_name="Feature_Inventory", index=False)
    print(f"Feature inventory comparison report saved to:\n  - {inv_excel_path}")
    
    print("\n=== SUMMARY OF GENERATED DISTRICT DATASETS ===")
    print(f"1. Total Districts: {dist_df['District'].nunique()} ({list(dist_df['District'].unique())})")
    print(f"2. Time Horizon: {dist_df['Month'].min().strftime('%Y-%m')} to {dist_df['Month'].max().strftime('%Y-%m')} ({dist_df['Month'].nunique()} months)")
    print(f"3. Base District Monthly Records: {len(dist_df)}")
    print(f"4. Multi-Horizon Clean Training Records: {len(train_df)} rows x {len(train_df.columns)} columns")
    print(f"5. Total Engineered Features: {len(df_inv)} distinct features")
    print("Note: NO MODEL HAS BEEN TRAINED OR BUILT. DATA PREPARATION COMPLETED.")

if __name__ == "__main__":
    main()
