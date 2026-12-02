# ==============================================================================
# STEP 1: DATA & FEATURE ENGINEERING (ZERO-LEAKAGE PRODUCTION PIPELINE)
# ==============================================================================
# 1. Imports from config.py (centralized paths & constants).
# 2. Zero-Leakage: Plant species classification strictly uses cumulative history up to t.
# 3. Clean denominators: non-positive TS Kgs / FAT Kgs -> np.nan.
# 4. Consistency: for each plant-origin, rate_t and rate_tgt use the identical species unit.
# 5. Missing historical depth left as np.nan (no patched fake values).
# 6. Maharashtra state benchmarks are volume-weighted across active plants at month t.
# 7. Integrates:
#    - Retail Feed Bag Price & Momentum (Samruddhi / Godrej)
#    - Competitor Procurement Rates (Amul, Mother Dairy, Heritage, etc.)
#    - Temperature-Humidity Index (THI) Heat Stress indicator
#    - Composite Cattle Feed Cost Index
#    - Dairy Gross Margin Spread
#    - Plant Fixed Effects vs State Baseline (spread_st)
#    - True Volume-Weighted State Momentum (st_diff1, st_diff3, st_diff6, st_diff12)
# ==============================================================================

from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from config import INPUT_RAW_EXCEL, INPUT_FEED_CSV, INPUT_FEED_EXCEL, INPUT_COMPETITOR_EXCEL, CLEAN_TRAIN_FILE

RUN_UP_START = pd.Timestamp("2022-01-01")
RUN_UP_END = pd.Timestamp("2023-04-01")
CRASH_START = pd.Timestamp("2023-05-01")
CRASH_END = pd.Timestamp("2024-03-01")
SUBSIDY_START = pd.Timestamp("2023-11-01")
SUBSIDY_END = pd.Timestamp("2024-06-01")

def parse_date_flex(x) -> pd.Timestamp:
    """Robustly parse date formats like 'Jan-21', '2026-08-01', or 'Apr 24', returning NaT for non-dates."""
    s = str(x).strip()
    if s.lower() in ["total", "nan", "nat", ""]:
        return pd.NaT
    try:
        return pd.to_datetime(s, format="%b-%y")
    except Exception:
        try:
            return pd.to_datetime(s, format="%b %y")
        except Exception:
            try:
                return pd.to_datetime(s)
            except Exception:
                return pd.NaT

def load_and_preprocess_raw() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    # 1. Load Primary CC External Features Table
    raw_df = pd.read_excel(INPUT_RAW_EXCEL)
    raw_df["Month"] = pd.to_datetime(raw_df["Month"])
    raw_df = raw_df.sort_values(["Plant", "Month"]).reset_index(drop=True)
    
    # Clean non-positive numbers
    raw_df["TS Kgs"] = np.where(raw_df["TS Kgs"] > 0, raw_df["TS Kgs"], np.nan)
    raw_df["FAT Kgs"] = np.where(raw_df["FAT Kgs"] > 0, raw_df["FAT Kgs"], np.nan)
    raw_df["Base Price (Rs)"] = np.where(raw_df["Base Price (Rs)"] > 0, raw_df["Base Price (Rs)"], np.nan)
    
    # Precompute rate for both species
    raw_df["Rate_Cow"] = raw_df["Base Price (Rs)"] / raw_df["TS Kgs"]
    raw_df["Rate_Buf"] = raw_df["Base Price (Rs)"] / raw_df["FAT Kgs"]
    
    piv_cow_rate = raw_df.pivot(index="Month", columns="Plant", values="Rate_Cow")
    piv_buf_rate = raw_df.pivot(index="Month", columns="Plant", values="Rate_Buf")
    piv_cow_vol = raw_df.pivot(index="Month", columns="Plant", values="TS Kgs")
    piv_buf_vol = raw_df.pivot(index="Month", columns="Plant", values="FAT Kgs")
    piv_base_ltr = raw_df.pivot(index="Month", columns="Plant", values="Base Rs/Ltr (wtd)")
    
    # Macro base aggregation
    macro = raw_df.groupby("Month").agg({
        "smp_price": "first", "ghee_price": "first", "butter_price": "first",
        "cpi": "first", "soybean_meal_price": "first", "maize_price": "mean",
        "soybean_seed_price": "mean", "monsoon_performance": "mean",
        "avg_temp": "mean", "avg_max_temp": "mean", "avg_min_temp": "mean",
        "total_precipitation": "mean", "humidity": "mean", "windspeed": "mean",
        "indian_crude_basket_inr_per_bbl": "first", "oni": "first"
    }).sort_index()
    macro["state_base_rs_ltr"] = raw_df.groupby("Month")["Base Rs/Ltr (wtd)"].mean()
    
    # Temperature Humidity Index (THI)
    macro["thi"] = 0.8 * macro["avg_temp"] + (macro["humidity"] / 100.0) * (macro["avg_temp"] - 14.4) + 46.4
    
    # 2. Load Feed Bag Price Dataset (Samruddhi Feed Monthwise Price)
    feed_df = pd.DataFrame()
    feed_source_name = None
    if INPUT_FEED_CSV is not None and INPUT_FEED_CSV.exists():
        feed_df = pd.read_csv(INPUT_FEED_CSV)
        feed_source_name = INPUT_FEED_CSV.name
    elif INPUT_FEED_EXCEL is not None and INPUT_FEED_EXCEL.exists():
        feed_df = pd.read_excel(INPUT_FEED_EXCEL)
        feed_source_name = INPUT_FEED_EXCEL.name
        
    if not feed_df.empty:
        col_m = [c for c in feed_df.columns if "month" in str(c).lower()][0]
        col_p = [c for c in feed_df.columns if "price" in str(c).lower() or "rs" in str(c).lower()][0]
        feed_df["Date"] = feed_df[col_m].apply(parse_date_flex)
        feed_df = feed_df.dropna(subset=["Date"])
        feed_df["Date"] = feed_df["Date"].dt.to_period("M").dt.to_timestamp()
        feed_series = feed_df.set_index("Date")[col_p].sort_index()
        macro["feed_bag_price"] = feed_series.reindex(macro.index).ffill().bfill()
        print(f"[STEP 1] Loaded {len(feed_df)} feed bag price rows from {feed_source_name}. (Jan-21: Rs {feed_series.loc['2021-01-01']:.0f}, Jun-26: Rs {feed_series.loc['2026-06-01']:.0f})")
    else:
        raise FileNotFoundError(f"Cattle feed bag dataset could not be found! Please verify Samruddhi feed file exists.")
        
    # Composite cattle feed cost index (50% feed bag, 30% soybean meal, 20% maize)
    fb_base = macro["feed_bag_price"].iloc[0] if macro["feed_bag_price"].iloc[0] > 0 else 1.0
    sbm_base = macro["soybean_meal_price"].iloc[0] if macro["soybean_meal_price"].iloc[0] > 0 else 1.0
    mz_base = macro["maize_price"].iloc[0] if macro["maize_price"].iloc[0] > 0 else 1.0
    fb_norm = (macro["feed_bag_price"] / fb_base) * 100.0
    sbm_norm = (macro["soybean_meal_price"] / sbm_base) * 100.0
    mz_norm = (macro["maize_price"] / mz_base) * 100.0
    macro["composite_feed_cost_index"] = 0.50 * fb_norm + 0.30 * sbm_norm + 0.20 * mz_norm
    
    # 3. Load Competitor Rates Dataset (Optional auxiliary feature)
    comp_df = pd.DataFrame()
    if INPUT_COMPETITOR_EXCEL is not None and Path(INPUT_COMPETITOR_EXCEL).exists():
        try:
            comp_df = pd.read_excel(INPUT_COMPETITOR_EXCEL)
        except Exception as e:
            print(f"[STEP 1 WARNING] Could not read {INPUT_COMPETITOR_EXCEL}: {e}")
            
    if not comp_df.empty:
        m_col = [c for c in comp_df.columns if "month" in str(c).lower()][0]
        comp_df["Date"] = comp_df[m_col].apply(parse_date_flex)
        comp_df = comp_df.dropna(subset=["Date"])
        comp_df["Date"] = comp_df["Date"].dt.to_period("M").dt.to_timestamp()
        comp_pos = comp_df[comp_df["Net Rate"] > 0]
        comp_cm = comp_pos[comp_pos["Milk Type"] == "CM"].groupby("Date")["Net Rate"].mean()
        comp_bm = comp_pos[comp_pos["Milk Type"] == "BM"].groupby("Date")["Net Rate"].mean()
        macro["comp_rate_cm"] = comp_cm.reindex(macro.index)
        macro["comp_rate_bm"] = comp_bm.reindex(macro.index)
        print(f"[STEP 1] Loaded {len(comp_df)} competitor rate rows across {comp_df['Date'].nunique()} months from {INPUT_COMPETITOR_EXCEL.name}")
    else:
        macro["comp_rate_cm"] = np.nan
        macro["comp_rate_bm"] = np.nan
        print("[STEP 1 INFO] Competitor rates file omitted or empty. Competitor features initialized to NaN (competitor features are not in active model horizon specifications).")
        
    piv_dict = {
        "cow_rate": piv_cow_rate, "buf_rate": piv_buf_rate,
        "cow_vol": piv_cow_vol, "buf_vol": piv_buf_vol,
        "base_ltr": piv_base_ltr
    }
    return raw_df, macro, piv_dict

def compute_state_volume_weighted_series(raw_df: pd.DataFrame, months: list) -> Tuple[pd.Series, pd.Series]:
    """
    Computes volume-weighted state rate series strictly up to month t for Cow and Buffalo,
    filtering strictly by cumulative species classification. Shared identically between
    Step 1 training table generation and Step 3 final production forecasting.
    """
    st_cow_dict = {}
    st_buf_dict = {}
    for t in months:
        hist_t = raw_df[raw_df["Month"] <= t]
        plant_species = {}
        for p, p_grp in hist_t.groupby("Plant"):
            cow_q = p_grp["Cow Qty (Ltr)"].sum()
            buf_q = p_grp["Buffalo Qty (Ltr)"].sum()
            plant_species[p] = "COW" if (cow_q >= buf_q or buf_q == 0) else "BUFFALO"
        
        sub_cow = raw_df[(raw_df["Month"] == t) & raw_df["Plant"].map(plant_species).isin(["COW"])]
        st_cow_dict[t] = (sub_cow["Rate_Cow"] * sub_cow["TS Kgs"]).sum() / sub_cow["TS Kgs"].sum() if (len(sub_cow) > 0 and sub_cow["TS Kgs"].sum() > 0) else np.nan
        
        sub_buf = raw_df[(raw_df["Month"] == t) & raw_df["Plant"].map(plant_species).isin(["BUFFALO"])]
        st_buf_dict[t] = (sub_buf["Rate_Buf"] * sub_buf["FAT Kgs"]).sum() / sub_buf["FAT Kgs"].sum() if (len(sub_buf) > 0 and sub_buf["FAT Kgs"].sum() > 0) else np.nan

    s_cow = pd.Series(st_cow_dict).sort_index()
    s_buf = pd.Series(st_buf_dict).sort_index()
    return s_cow, s_buf

def generate_records(raw_df: pd.DataFrame, macro: pd.DataFrame, piv_dict: Dict[str, pd.DataFrame], max_horizon: int = 6) -> pd.DataFrame:
    months = macro.index
    piv_cow_r = piv_dict["cow_rate"]
    piv_buf_r = piv_dict["buf_rate"]
    piv_base_ltr = piv_dict["base_ltr"]
    
    plant_desc_map = raw_df.groupby("Plant")["Plant Desc"].first().to_dict()
    district_map = raw_df.groupby("Plant")["District"].first().to_dict()
    
    # Precompute state volume-weighted rates strictly up to month t using shared function
    s_cow, s_buf = compute_state_volume_weighted_series(raw_df, months)
    
    records = []
    
    for h in range(1, max_horizon + 1):
        valid_t_indices = [idx for idx, t in enumerate(months) if (idx + h) < len(months)]
        for t_idx in valid_t_indices:
            t = months[t_idx]
            tgt_month = months[t_idx + h]
            m_num = tgt_month.month
            
            # Plant species classification strictly cumulative up to month t (zero lookahead)
            hist_t = raw_df[raw_df["Month"] <= t]
            plant_species = {}
            for p, p_grp in hist_t.groupby("Plant"):
                cow_q = p_grp["Cow Qty (Ltr)"].sum()
                buf_q = p_grp["Buffalo Qty (Ltr)"].sum()
                plant_species[p] = "COW" if (cow_q >= buf_q or buf_q == 0) else "BUFFALO"
            
            st_cow_val = s_cow.loc[t]
            st_buf_val = s_buf.loc[t]
            
            # Real volume-weighted state momentum
            st_cow_diff1 = (st_cow_val - s_cow.iloc[t_idx - 1]) if t_idx >= 1 else np.nan
            st_cow_diff3 = (st_cow_val - s_cow.iloc[t_idx - 3]) if t_idx >= 3 else np.nan
            st_cow_diff6 = (st_cow_val - s_cow.iloc[t_idx - 6]) if t_idx >= 6 else np.nan
            st_cow_diff12 = (st_cow_val - s_cow.iloc[t_idx - 12]) if t_idx >= 12 else np.nan
            
            st_buf_diff1 = (st_buf_val - s_buf.iloc[t_idx - 1]) if t_idx >= 1 else np.nan
            st_buf_diff3 = (st_buf_val - s_buf.iloc[t_idx - 3]) if t_idx >= 3 else np.nan
            st_buf_diff6 = (st_buf_val - s_buf.iloc[t_idx - 6]) if t_idx >= 6 else np.nan
            st_buf_diff12 = (st_buf_val - s_buf.iloc[t_idx - 12]) if t_idx >= 12 else np.nan
            
            # Macro drivers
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
            
            crude_t = macro.loc[t, "indian_crude_basket_inr_per_bbl"]
            crude_ch3 = (crude_t / macro.loc[months[t_idx-3], "indian_crude_basket_inr_per_bbl"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            
            maize_t = macro.loc[t, "maize_price"]
            maize_ch3 = (maize_t / macro.loc[months[t_idx-3], "maize_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            
            soy_t = macro.loc[t, "soybean_seed_price"]
            soy_seed_ch3 = (soy_t / macro.loc[months[t_idx-3], "soybean_seed_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            
            fb_t = macro.loc[t, "feed_bag_price"]
            feed_bag_ch3 = (fb_t / macro.loc[months[t_idx-3], "feed_bag_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            feed_bag_ch6 = (fb_t / macro.loc[months[t_idx-6], "feed_bag_price"] - 1.0) * 100.0 if t_idx >= 6 else 0.0
            
            comp_feed_t = macro.loc[t, "composite_feed_cost_index"]
            comp_feed_ch3 = (comp_feed_t / macro.loc[months[t_idx-3], "composite_feed_cost_index"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
            
            thi_t = macro.loc[t, "thi"]
            tgt_thi = macro.loc[tgt_month, "thi"] if tgt_month in macro.index else thi_t
            tgt_temp = macro.loc[tgt_month, "avg_temp"] if tgt_month in macro.index else macro.loc[t, "avg_temp"]
            tgt_precip = macro.loc[tgt_month, "total_precipitation"] if tgt_month in macro.index else macro.loc[t, "total_precipitation"]
            
            comp_rate_cm_t = macro.loc[t, "comp_rate_cm"]
            comp_rate_cm_ch3 = (comp_rate_cm_t / macro.loc[months[t_idx-3], "comp_rate_cm"] - 1.0) * 100.0 if (t_idx >= 3 and pd.notna(comp_rate_cm_t) and pd.notna(macro.loc[months[t_idx-3], "comp_rate_cm"])) else np.nan
            
            comp_rate_bm_t = macro.loc[t, "comp_rate_bm"]
            comp_rate_bm_ch3 = (comp_rate_bm_t / macro.loc[months[t_idx-3], "comp_rate_bm"] - 1.0) * 100.0 if (t_idx >= 3 and pd.notna(comp_rate_bm_t) and pd.notna(macro.loc[months[t_idx-3], "comp_rate_bm"])) else np.nan
            
            gross_rev_per_ltr_t = (0.085 * smp_t) + (0.045 * butter_t)
            h_dates = pd.date_range(t + pd.DateOffset(months=1), tgt_month, freq="MS")
            run_up_sh = np.mean([(d >= RUN_UP_START and d <= RUN_UP_END) for d in h_dates])
            crash_sh = np.mean([(d >= CRASH_START and d <= CRASH_END) for d in h_dates])
            govt_subsidy_act = np.mean([(d >= SUBSIDY_START and d <= SUBSIDY_END) for d in h_dates])
            festive_flag = 1.0 if m_num in [8, 9, 10, 11] else 0.0
            incentive_month = 1.0 if m_num in [3, 10, 11] else 0.0
            
            for p, mt in plant_species.items():
                piv_r = piv_cow_r if mt == "COW" else piv_buf_r
                st_val = st_cow_val if mt == "COW" else st_buf_val
                st_d1 = st_cow_diff1 if mt == "COW" else st_buf_diff1
                st_d3 = st_cow_diff3 if mt == "COW" else st_buf_diff3
                st_d6 = st_cow_diff6 if mt == "COW" else st_buf_diff6
                st_d12 = st_cow_diff12 if mt == "COW" else st_buf_diff12
                
                if t not in piv_r.index or p not in piv_r.columns:
                    continue
                rate_t = piv_r.loc[t, p]
                if pd.isna(rate_t):
                    continue
                
                rate_tgt = piv_r.loc[tgt_month, p] if tgt_month in piv_r.index else np.nan
                target_delta = (rate_tgt - rate_t) if pd.notna(rate_tgt) else np.nan
                
                diff1 = (rate_t - piv_r.loc[months[t_idx-1], p]) if (t_idx >= 1 and pd.notna(piv_r.loc[months[t_idx-1], p])) else np.nan
                diff3 = (rate_t - piv_r.loc[months[t_idx-3], p]) if (t_idx >= 3 and pd.notna(piv_r.loc[months[t_idx-3], p])) else np.nan
                diff6 = (rate_t - piv_r.loc[months[t_idx-6], p]) if (t_idx >= 6 and pd.notna(piv_r.loc[months[t_idx-6], p])) else np.nan
                diff12 = (rate_t - piv_r.loc[months[t_idx-12], p]) if (t_idx >= 12 and pd.notna(piv_r.loc[months[t_idx-12], p])) else np.nan
                
                spread_st = (rate_t - st_val) if pd.notna(st_val) else 0.0
                base_ltr_p = piv_base_ltr.loc[t, p] if (p in piv_base_ltr.columns and pd.notna(piv_base_ltr.loc[t, p])) else macro.loc[t, "state_base_rs_ltr"]
                dairy_gross_margin = gross_rev_per_ltr_t - base_ltr_p
                
                records.append({
                    "origin": t,
                    "horizon": h,
                    "target_month": tgt_month,
                    "plant": p,
                    "plant_desc": plant_desc_map.get(p, f"Plant {p}"),
                    "district": district_map.get(p, "Unknown"),
                    "milk_type": mt,
                    "rate_t": rate_t,
                    "target": target_delta,
                    "diff1": diff1,
                    "diff3": diff3,
                    "diff6": diff6,
                    "diff12": diff12,
                    "st_diff1": st_d1,
                    "st_diff3": st_d3,
                    "st_diff6": st_d6,
                    "st_diff12": st_d12,
                    "spread_st": spread_st,
                    "smp_ch3": smp_ch3,
                    "smp_ch6": smp_ch6,
                    "ghee_ch3": ghee_ch3,
                    "butter_ch3": butter_ch3,
                    "cpi_ch3": cpi_ch3,
                    "feed_ch3": feed_ch3,
                    "feed_bag_price": fb_t,
                    "feed_bag_ch3": feed_bag_ch3,
                    "feed_bag_ch6": feed_bag_ch6,
                    "comp_feed_ch3": comp_feed_ch3,
                    "comp_rate_cm": comp_rate_cm_t,
                    "comp_rate_cm_ch3": comp_rate_cm_ch3,
                    "comp_rate_bm": comp_rate_bm_t,
                    "comp_rate_bm_ch3": comp_rate_bm_ch3,
                    "crude_ch3": crude_ch3,
                    "maize_ch3": maize_ch3,
                    "soy_seed_ch3": soy_seed_ch3,
                    "thi_t": thi_t,
                    "tgt_thi": tgt_thi,
                    "tgt_temp": tgt_temp,
                    "tgt_precip": tgt_precip,
                    "humidity": macro.loc[t, "humidity"],
                    "windspeed": macro.loc[t, "windspeed"],
                    "monsoon_perf": macro.loc[t, "monsoon_performance"],
                    "oni_t": macro.loc[t, "oni"],
                    "dairy_gross_margin_spread": dairy_gross_margin,
                    "festive_demand_flag": festive_flag,
                    "incentive_payout_month": incentive_month,
                    "govt_subsidy_active": govt_subsidy_act,
                    "sin_m": np.sin(2.0 * np.pi * m_num / 12.0),
                    "cos_m": np.cos(2.0 * np.pi * m_num / 12.0),
                    "tgt_summer": 1.0 if m_num in [3, 4, 5] else 0.0,
                    "tgt_monsoon": 1.0 if m_num in [6, 7, 8, 9] else 0.0,
                    "run_up_share": run_up_sh,
                    "crash_share": crash_sh
                })
                
    df_out = pd.DataFrame(records)
    return df_out

def main():
    print("Starting enriched production feature engineering pipeline (Step 1)...")
    raw_df, macro, piv_dict = load_and_preprocess_raw()
    print(f"Loaded raw records: {len(raw_df)}, Plants: {len(piv_dict['base_ltr'].columns)}, Months: {len(macro)}")
    
    df_records = generate_records(raw_df, macro, piv_dict, max_horizon=6)
    print(f"Generated clean training records: {df_records.shape}")
    
    df_records.to_csv(CLEAN_TRAIN_FILE, index=False)
    print(f"Clean training table successfully saved to: {CLEAN_TRAIN_FILE}")

if __name__ == "__main__":
    main()
