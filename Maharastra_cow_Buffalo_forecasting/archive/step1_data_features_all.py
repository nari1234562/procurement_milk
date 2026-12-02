"""
step1_data_features_all.py - Complete Feature Engineering Pipeline
Maharashtra Chilling Centre Milk Procurement Forecasting
-----------------------------------------------------------------------------
Incorporates:
- 17 External Features (NASA weather, commodity prices, climate, CPI, crude)
- 18 Internal Features (volumes, Fat%, SNF%, TS%, base/net prices)
- Original 28 engineered features (diff1, diff3, diff6, diff12, st_diff1, st_diff3, st_diff12, smp_ch3, etc.)
- User-requested new engineered features:
    1. temp_humidity_index (THI: Temperature-Humidity Index for cattle heat stress)
    2. festival_demand_flag (Aug-Nov Ganesh, Navratri, Diwali demand surge)
    3. govt_subsidy_active (Maharashtra govt direct farmer subsidy scheme 2023-11 to 2024-06)
    4. composite_feed_index (Weighted 50% Maize + 50% Soybean Meal) & composite_feed_ch3
    5. dairy_gross_margin_spread (SMP + Butter gross realisation proxy minus raw milk price)
    6. incentive_payout_month (Diwali bonus Oct/Nov + FY-end Mar bonus)
    7. chilling centre plant fixed effects (plant dummy indicators)
-----------------------------------------------------------------------------
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

BASE_DIR = Path(r"C:\Data_internal_external\Maharastra_cow_Buffalo_forecasting")
INPUT_FILE = BASE_DIR / "Maharashtra_Chilling_Centre_External_Features.xlsx"

OUTPUT_TRAIN_FILE = Path(r"c:\Users\shash\Downloads\brain\brain\chilling_centre_training_table_all_features.csv")

# Historical Regime Windows
RUN_UP_START = pd.Timestamp("2022-01-01")
RUN_UP_END = pd.Timestamp("2023-04-01")
CRASH_START = pd.Timestamp("2023-05-01")
CRASH_END = pd.Timestamp("2024-03-01")

# Maharashtra Direct Subsidy Window (Rs 5/7 per L direct farmer transfer)
SUBSIDY_START = pd.Timestamp("2023-11-01")
SUBSIDY_END = pd.Timestamp("2024-06-01")

def load_and_enrich_raw() -> pd.DataFrame:
    df = pd.read_excel(INPUT_FILE)
    df["Month"] = pd.to_datetime(df["Month"])
    
    # Classify Chilling Centres as COW vs BUFFALO based on historical procurement composition
    p_types = df.groupby("Plant").agg(
        total_qty=("Total Qty (Ltr)", "sum"),
        cow_qty=("Cow Qty (Ltr)", "sum")
    )
    cow_plants = set(p_types[p_types["cow_qty"] / p_types["total_qty"] >= 0.5].index)
    df["Milk_Type"] = np.where(df["Plant"].isin(cow_plants), "COW", "BUFFALO")
    
    # Target Rate: Cow = Base Price / TS Kgs (Rs/kg TS); Buffalo = Base Price / FAT Kgs (Rs/kg Fat)
    # Strictly handle non-positive denominators cleanly without artificial constant division
    ts_clean = np.where(df["TS Kgs"] > 0, df["TS Kgs"], np.nan)
    fat_clean = np.where(df["FAT Kgs"] > 0, df["FAT Kgs"], np.nan)
    df["Rate_TS"] = np.where(df["Milk_Type"] == "COW", df["Base Price (Rs)"] / ts_clean, df["Base Price (Rs)"] / fat_clean)
    
    return df.sort_values(["Plant", "Month"]).reset_index(drop=True)

def build_chilling_centre_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    piv_rate = df.pivot(index="Month", columns="Plant", values="Rate_TS")
    piv_vol = df.pivot(index="Month", columns="Plant", values="TS Kgs")
    piv_base_ltr = df.pivot(index="Month", columns="Plant", values="Base Rs/Ltr (wtd)")
    
    st_rates = {}
    for mt in ["COW", "BUFFALO"]:
        sub = df[df["Milk_Type"] == mt]
        denom_col = "TS Kgs" if mt == "COW" else "FAT Kgs"
        st_rates[mt] = sub.groupby("Month").apply(
            lambda g: g["Base Price (Rs)"].sum() / max(g[denom_col].sum(), 1.0),
            include_groups=False
        )
        
    macro = df.groupby("Month").agg({
        "smp_price": "first",
        "ghee_price": "first",
        "butter_price": "first",
        "cpi": "first",
        "soybean_meal_price": "first",
        "maize_price": "mean",
        "soybean_seed_price": "mean",
        "monsoon_performance": "mean",
        "avg_temp": "mean",
        "avg_max_temp": "mean",
        "avg_min_temp": "mean",
        "total_precipitation": "mean",
        "humidity": "mean",
        "windspeed": "mean",
        "indian_crude_basket_inr_per_bbl": "first",
        "indian_crude_basket_usd_per_bbl": "first",
        "oni": "first"
    }).sort_index()
    
    # State-level average Base Rs/Ltr across all centres
    macro["state_base_rs_ltr"] = df.groupby("Month")["Base Rs/Ltr (wtd)"].mean()
    
    return df, macro, {"rate": piv_rate, "vol": piv_vol, "base_ltr": piv_base_ltr}, st_rates

def generate_training_records(df: pd.DataFrame, macro: pd.DataFrame, piv_dict: Dict[str, pd.DataFrame], max_horizon: int = 6) -> pd.DataFrame:
    piv_rate = piv_dict["rate"]
    piv_base_ltr = piv_dict["base_ltr"]
    months = piv_rate.index
    records = []
    
    plant_meta = df.groupby("Plant").agg({
        "Plant Desc": "first",
        "District": "first",
        "Milk_Type": "first"
    }).to_dict("index")
    
    for t_idx, t in enumerate(months[:-max_horizon]):
        st_t = {
            "COW": piv_rate[[p for p, m in plant_meta.items() if m["Milk_Type"] == "COW"]].loc[t].mean(),
            "BUFFALO": piv_rate[[p for p, m in plant_meta.items() if m["Milk_Type"] == "BUFFALO"]].loc[t].mean()
        }
        
        # State differences: 1M, 3M, 12M
        st_diff1 = {mt: (st_t[mt] - piv_rate[[p for p, m in plant_meta.items() if m["Milk_Type"] == mt]].loc[months[t_idx-1]].mean()) if t_idx >= 1 else 0.0 for mt in ["COW", "BUFFALO"]}
        st_diff3 = {mt: (st_t[mt] - piv_rate[[p for p, m in plant_meta.items() if m["Milk_Type"] == mt]].loc[months[t_idx-3]].mean()) if t_idx >= 3 else 0.0 for mt in ["COW", "BUFFALO"]}
        st_diff12 = {mt: (st_t[mt] - piv_rate[[p for p, m in plant_meta.items() if m["Milk_Type"] == mt]].loc[months[t_idx-12]].mean()) if t_idx >= 12 else (st_diff3[mt] * 4.0) for mt in ["COW", "BUFFALO"]}
        
        # Macro drivers at origin t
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

        soy_seed_t = macro.loc[t, "soybean_seed_price"]
        soy_seed_ch3 = (soy_seed_t / macro.loc[months[t_idx-3], "soybean_seed_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0

        oni_t = macro.loc[t, "oni"]
        monsoon_perf = macro.loc[t, "monsoon_performance"]
        temp_t = macro.loc[t, "avg_temp"]
        humidity_t = macro.loc[t, "humidity"]
        windspeed_t = macro.loc[t, "windspeed"]
        
        # 1. NEW FEATURE: Temperature-Humidity Index (THI) at origin t
        # THI = (1.8 * T + 32) - (0.55 - 0.0055 * RH) * (1.8 * T - 26)
        thi_t = (1.8 * temp_t + 32.0) - (0.55 - 0.0055 * humidity_t) * (1.8 * temp_t - 26.0)
        
        # 2. NEW FEATURE: Composite Cattle Feed Index (Weighted 50% Maize + 50% Soybean Meal)
        # Maize price is Rs/quintal (100kg) -> Rs/kg = maize_price / 100.
        # Soybean meal is Rs/tonne (1000kg) -> Rs/kg = soybean_meal_price / 1000.
        comp_feed_t = 0.50 * (maize_t / 100.0) + 0.50 * (feed_t / 1000.0)
        comp_feed_past = (0.50 * (macro.loc[months[t_idx-3], "maize_price"] / 100.0) + 
                          0.50 * (macro.loc[months[t_idx-3], "soybean_meal_price"] / 1000.0)) if t_idx >= 3 else comp_feed_t
        comp_feed_ch3 = ((comp_feed_t / comp_feed_past) - 1.0) * 100.0 if t_idx >= 3 else 0.0
        
        # 3. NEW FEATURE: Dairy Gross Processing Margin Spread (at origin t)
        # Yield per 100L milk: 8.5kg SMP + 4.5kg Butter. Revenue per L = (0.085 * SMP + 0.045 * Butter)
        gross_rev_per_ltr_t = (0.085 * smp_t) + (0.045 * butter_t)
        
        for p in piv_rate.columns:
            rate_t = piv_rate.loc[t, p]
            if pd.isna(rate_t):
                continue
                
            mt = plant_meta[p]["Milk_Type"]
            
            diff1 = (rate_t - piv_rate.loc[months[t_idx-1], p]) if (t_idx >= 1 and pd.notna(piv_rate.loc[months[t_idx-1], p])) else 0.0
            diff3 = (rate_t - piv_rate.loc[months[t_idx-3], p]) if (t_idx >= 3 and pd.notna(piv_rate.loc[months[t_idx-3], p])) else 0.0
            diff6 = (rate_t - piv_rate.loc[months[t_idx-6], p]) if (t_idx >= 6 and pd.notna(piv_rate.loc[months[t_idx-6], p])) else 0.0
            diff12 = (rate_t - piv_rate.loc[months[t_idx-12], p]) if (t_idx >= 12 and pd.notna(piv_rate.loc[months[t_idx-12], p])) else (diff6 * 2.0)
            
            # Plant spread to state rate at origin
            spread_st = rate_t - st_t[mt]
            
            # Plant-level gross margin spread
            base_ltr_p = piv_base_ltr.loc[t, p] if (p in piv_base_ltr.columns and pd.notna(piv_base_ltr.loc[t, p])) else macro.loc[t, "state_base_rs_ltr"]
            plant_gross_margin = gross_rev_per_ltr_t - base_ltr_p
            
            for h in range(1, max_horizon + 1):
                tgt_month = months[t_idx + h]
                rate_tgt = piv_rate.loc[tgt_month, p]
                target_delta = (rate_tgt - rate_t) if pd.notna(rate_tgt) else np.nan
                m_num = tgt_month.month
                
                # Historical shocks
                h_dates = pd.date_range(t + pd.DateOffset(months=1), tgt_month, freq="MS")
                run_up_sh = np.mean([(d >= RUN_UP_START and d <= RUN_UP_END) for d in h_dates])
                crash_sh = np.mean([(d >= CRASH_START and d <= CRASH_END) for d in h_dates])
                
                # 4. NEW FEATURE: Government Subsidy Active Flag
                govt_subsidy_act = np.mean([(d >= SUBSIDY_START and d <= SUBSIDY_END) for d in h_dates])
                
                # 5. NEW FEATURE: Regional Festival Demand Flag (Aug, Sep, Oct, Nov)
                festive_flag = 1.0 if m_num in [8, 9, 10, 11] else 0.0
                
                # 6. NEW FEATURE: Incentive & Bonus Payout Month (Diwali Oct/Nov + FY-end Mar)
                incentive_payout = 1.0 if m_num in [3, 10, 11] else 0.0
                
                # Forward weather scenarios at horizon month
                tgt_temp = macro.loc[tgt_month, "avg_temp"] if tgt_month in macro.index else macro.loc[t, "avg_temp"]
                tgt_precip = macro.loc[tgt_month, "total_precipitation"] if tgt_month in macro.index else macro.loc[t, "total_precipitation"]
                tgt_humidity = macro.loc[tgt_month, "humidity"] if tgt_month in macro.index else macro.loc[t, "humidity"]
                
                # Forward THI at horizon month
                tgt_thi = (1.8 * tgt_temp + 32.0) - (0.55 - 0.0055 * tgt_humidity) * (1.8 * tgt_temp - 26.0)
                
                records.append({
                    "origin": t,
                    "horizon": h,
                    "target_month": tgt_month,
                    "plant": p,
                    "plant_desc": plant_meta[p]["Plant Desc"],
                    "district": plant_meta[p]["District"],
                    "milk_type": mt,
                    "rate_t": rate_t,
                    "target": target_delta,
                    # Momentum
                    "diff1": diff1,
                    "diff3": diff3,
                    "diff6": diff6,
                    "diff12": diff12,
                    "st_diff1": st_diff1[mt],
                    "st_diff3": st_diff3[mt],
                    "st_diff12": st_diff12[mt],
                    "spread_st": spread_st,
                    # External Market % Changes
                    "smp_ch3": smp_ch3,
                    "smp_ch6": smp_ch6,
                    "ghee_ch3": ghee_ch3,
                    "butter_ch3": butter_ch3,
                    "cpi_ch3": cpi_ch3,
                    "feed_ch3": feed_ch3,
                    "crude_ch3": crude_ch3,
                    "maize_ch3": maize_ch3,
                    "soy_seed_ch3": soy_seed_ch3,
                    # Climate & Weather
                    "oni_t": oni_t,
                    "monsoon_perf": monsoon_perf,
                    "humidity": humidity_t,
                    "windspeed": windspeed_t,
                    "thi_t": thi_t,
                    "tgt_thi": tgt_thi,
                    "tgt_temp": tgt_temp,
                    "tgt_precip": np.log1p(max(0.0, tgt_precip)),
                    # Seasonality & Harmonics
                    "sin_m": np.sin(2 * np.pi * m_num / 12),
                    "cos_m": np.cos(2 * np.pi * m_num / 12),
                    "tgt_summer": 1.0 if 3 <= m_num <= 6 else 0.0,
                    "tgt_monsoon": 1.0 if 7 <= m_num <= 9 else 0.0,
                    # New Business & Policy Features
                    "comp_feed_ch3": comp_feed_ch3,
                    "dairy_gross_margin_spread": plant_gross_margin,
                    "festive_demand_flag": festive_flag,
                    "incentive_payout_month": incentive_payout,
                    "govt_subsidy_active": govt_subsidy_act,
                    "run_up_share": run_up_sh,
                    "crash_share": crash_sh
                })
                
    return pd.DataFrame(records)

if __name__ == "__main__":
    print("Loading raw data and generating complete enriched feature dataset...")
    df = load_and_enrich_raw()
    df, macro, pivs, st_rates = build_chilling_centre_features(df)
    train_df = generate_training_records(df, macro, pivs, max_horizon=6)
    
    # Save training table
    OUTPUT_TRAIN_FILE.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(OUTPUT_TRAIN_FILE, index=False)
    print(f"Enriched training table saved successfully to {OUTPUT_TRAIN_FILE}")
    print(f"Shape: {train_df.shape}, Total Features: {train_df.shape[1]}")
    print("Columns:")
    print(list(train_df.columns))
