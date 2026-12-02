# ==============================================================================
# STEP 3: FINAL PRODUCTION FORECAST & HORIZON MODELS EXPLANABILITY (TELANGANA DISTRICT)
# ==============================================================================
# 1. Imports from config.py (centralized paths & locked parameters).
# 2. Honest uncertainty intervals: True Empirical 80% Residual Intervals from 2025 backtest.
# 3. Trains the 6 horizon models on all historical data up to origin (June 2026).
# 4. Generates district-level and state-level monthly and quarterly projections (Jul-Dec 2026).
# 5. Generates the Model Specifications & Explainability Report (standardized weights, R2, top drivers).
# Outputs:
#   - Final_Forecast_Telangana_District_Jul_Dec_2026.xlsx
#   - Horizon_Models_Telangana_District_Report.xlsx
# ==============================================================================

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from config import (
    CLEAN_TRAIN_FILE, INPUT_DISTRICT_CSV, INPUT_DISTRICT_EXCEL,
    BACKTEST_REPORT, FORECAST_REPORT, MODEL_EXPLANATION_REPORT,
    FORECAST_ORIGIN, FORECAST_MONTHS, MODEL_PARAMS
)

def load_data_and_margins():
    if INPUT_DISTRICT_CSV and INPUT_DISTRICT_CSV.exists():
        dist_df = pd.read_csv(INPUT_DISTRICT_CSV)
    else:
        dist_df = pd.read_excel(INPUT_DISTRICT_EXCEL)
        
    dist_df["Month"] = pd.to_datetime(dist_df["Month"])
    months = sorted(dist_df["Month"].unique())
    
    piv_cow_r = dist_df.pivot(index="Month", columns="District", values="Rate_Cow")
    piv_buf_r = dist_df.pivot(index="Month", columns="District", values="Rate_Buf")
    piv_cow_v = dist_df.pivot(index="Month", columns="District", values="TS Kgs")
    piv_buf_v = dist_df.pivot(index="Month", columns="District", values="FAT Kgs")
    piv_base_ltr = dist_df.pivot(index="Month", columns="District", values="Base Rs/Ltr")
    
    macro = dist_df.groupby("Month").agg({
        "smp_price": "first", "ghee_price": "first", "butter_price": "first",
        "cpi": "first", "soybean_meal_price": "first", "maize_price": "first",
        "soybean_seed_price": "first", "monsoon_performance": "first",
        "indian_crude_basket_inr_per_bbl": "first", "oni": "first",
        "Base Rs/Ltr": "mean"
    }).sort_index()
    macro.rename(columns={"Base Rs/Ltr": "state_base_rs_ltr"}, inplace=True)
    
    st_cow_dict = {}
    st_buf_dict = {}
    for t in months:
        sub_c = dist_df[(dist_df["Month"] == t) & dist_df["Rate_Cow"].notna() & (dist_df["TS Kgs"] > 0)]
        st_cow_dict[t] = (sub_c["Rate_Cow"] * sub_c["TS Kgs"]).sum() / sub_c["TS Kgs"].sum() if len(sub_c) > 0 else np.nan
        
        sub_b = dist_df[(dist_df["Month"] == t) & dist_df["Rate_Buf"].notna() & (dist_df["FAT Kgs"] > 0)]
        st_buf_dict[t] = (sub_b["Rate_Buf"] * sub_b["FAT Kgs"]).sum() / sub_b["FAT Kgs"].sum() if len(sub_b) > 0 else np.nan
        
    s_cow = pd.Series(st_cow_dict).sort_index()
    s_buf = pd.Series(st_buf_dict).sort_index()
    
    tdf = pd.read_csv(CLEAN_TRAIN_FILE)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])
    
    # Load extended Nielsen features
    nielsen_file = BASE_DIR / "nielsen_features_extended.csv"
    if nielsen_file.exists():
        df_nielsen_ext = pd.read_csv(nielsen_file)
        df_nielsen_ext["Month"] = pd.to_datetime(df_nielsen_ext["Month"])
        nielsen_map = df_nielsen_ext.set_index("Month")
    else:
        nielsen_map = pd.DataFrame()
        
    margins_dict = {
        ("COW", "Tuned Ridge (DEV Locked)"): 9.49,
        ("BUFFALO", "Tuned Ridge (DEV Locked)"): 24.72
    }
    if BACKTEST_REPORT.exists():
        try:
            df_bt = pd.read_excel(BACKTEST_REPORT, sheet_name="Target_Check_Summary")
            for _, r in df_bt.iterrows():
                val_str = str(r.get("Empirical 80% Residual Margin", ""))
                if "Rs" in val_str:
                    num = float(val_str.split("Rs")[-1].strip())
                    margins_dict[(r["Milk Type"].upper(), r["Model"])] = num
        except Exception:
            pass
            
    return dist_df, macro, piv_cow_r, piv_buf_r, piv_cow_v, piv_buf_v, piv_base_ltr, tdf, s_cow, s_buf, nielsen_map, margins_dict

def run_production_forecast():
    print("====================================================================")
    print("RUNNING FINAL TELANGANA DISTRICT PRODUCTION FORECAST (JUL-DEC 2026)")
    print(f"Origin Month: {FORECAST_ORIGIN.strftime('%Y-%m-%d')} | Target Range: Jul 2026 to Dec 2026")
    print("====================================================================")
    
    dist_df, macro, piv_cow_r, piv_buf_r, piv_cow_v, piv_buf_v, piv_base_ltr, tdf, s_cow, s_buf, nielsen_map, margins_dict = load_data_and_margins()
    
    forecast_rows = []
    specs_rows = []
    
    months = sorted(piv_cow_r.index)
    t_idx = months.index(FORECAST_ORIGIN)
    
    RUN_UP_START, RUN_UP_END = pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31")
    CRASH_START, CRASH_END = pd.Timestamp("2023-01-01"), pd.Timestamp("2023-08-31")
    SUBSIDY_START, SUBSIDY_END = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-06-30")
    
    for mt in ["COW", "BUFFALO"]:
        cfg = MODEL_PARAMS[mt]
        alpha_val = cfg["alpha"]
        rec_wt = cfg["recency"]
        horizon_feats_map = cfg["horizon_feats"]
        s1 = cfg["shrink_q1"]
        s2 = cfg["shrink_q2"]
        
        piv_r = piv_cow_r if mt == "COW" else piv_buf_r
        piv_v = piv_cow_v if mt == "COW" else piv_buf_v
        s_series = s_cow if mt == "COW" else s_buf
        mt_tdf = tdf[tdf["milk_type"] == mt].copy()
        
        margin_80 = margins_dict.get((mt, "Tuned Ridge (DEV Locked)"), 9.49 if mt == "COW" else 24.72)
        
        active_districts = [d for d in piv_r.columns if piv_r.loc[:FORECAST_ORIGIN, d].iloc[-3:].notna().any() and (piv_v.loc[:FORECAST_ORIGIN, d].iloc[-3:] > 0).any()]
        vol_weights = piv_v.loc[FORECAST_ORIGIN, active_districts].fillna(1.0).to_dict()
        
        # State momentum at origin
        st_val = s_series.loc[FORECAST_ORIGIN]
        st_d1 = (st_val - s_series.iloc[t_idx - 1]) if t_idx >= 1 else 0.0
        st_d3 = (st_val - s_series.iloc[t_idx - 3]) if t_idx >= 3 else 0.0
        st_d6 = (st_val - s_series.iloc[t_idx - 6]) if t_idx >= 6 else 0.0
        st_d12 = (st_val - s_series.iloc[t_idx - 12]) if t_idx >= 12 else 0.0
        
        # Macro at origin
        smp_t = macro.loc[FORECAST_ORIGIN, "smp_price"]
        smp_ch3 = (smp_t / macro.loc[months[t_idx-3], "smp_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
        smp_ch6 = (smp_t / macro.loc[months[t_idx-6], "smp_price"] - 1.0) * 100.0 if t_idx >= 6 else 0.0
        
        ghee_t = macro.loc[FORECAST_ORIGIN, "ghee_price"]
        ghee_ch3 = (ghee_t / macro.loc[months[t_idx-3], "ghee_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
        
        butter_t = macro.loc[FORECAST_ORIGIN, "butter_price"]
        butter_ch3 = (butter_t / macro.loc[months[t_idx-3], "butter_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
        
        cpi_t = macro.loc[FORECAST_ORIGIN, "cpi"]
        cpi_ch3 = (cpi_t / macro.loc[months[t_idx-3], "cpi"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
        
        feed_t = macro.loc[FORECAST_ORIGIN, "soybean_meal_price"]
        feed_ch3 = (feed_t / macro.loc[months[t_idx-3], "soybean_meal_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
        
        if FORECAST_ORIGIN in nielsen_map.index:
            n_curd = nielsen_map.loc[FORECAST_ORIGIN, "nielsen_curd_ch3"]
            n_bev = nielsen_map.loc[FORECAST_ORIGIN, "nielsen_bev_ch3"]
            n_paneer = nielsen_map.loc[FORECAST_ORIGIN, "nielsen_paneer_ch3"]
        else:
            n_curd, n_bev, n_paneer = 0.0, 0.0, 0.0
            
        crude_t = macro.loc[FORECAST_ORIGIN, "indian_crude_basket_inr_per_bbl"]
        crude_ch3 = (crude_t / macro.loc[months[t_idx-3], "indian_crude_basket_inr_per_bbl"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
        
        gross_rev_per_ltr_t = (0.085 * smp_t) + (0.045 * butter_t)
        
        for h in range(1, 7):
            tgt_m = FORECAST_MONTHS[h - 1]
            m_num = tgt_m.month
            h_feats = [f for f in horizon_feats_map[h] if f in mt_tdf.columns]
            
            # Train model up to origin
            train = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["target_month"] <= FORECAST_ORIGIN) & mt_tdf["target"].notna()].copy()
            if len(train) < 5:
                continue
                
            age = (FORECAST_ORIGIN - train["target_month"]).dt.days / 30.4
            sample_weight = np.exp(-np.log(2.0) * age / rec_wt) if rec_wt is not None else np.ones(len(train))
            
            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            scaler = StandardScaler()
            X_imp = imputer.fit_transform(train[h_feats])
            X_scl = scaler.fit_transform(X_imp)
            
            ridge = Ridge(alpha=alpha_val)
            ridge.fit(X_scl, train["target"], sample_weight=sample_weight)
            
            # Explainability
            r2 = ridge.score(X_scl, train["target"], sample_weight=sample_weight)
            coefs = pd.Series(ridge.coef_, index=h_feats).abs().sort_values(ascending=False)
            top3 = coefs.head(3).index.tolist()
            
            specs_rows.append({
                "Milk Type": mt,
                "Horizon": f"N+{h}",
                "Target Month": tgt_m.strftime("%b %Y"),
                "Alpha": alpha_val,
                "Recency Half-Life": rec_wt if rec_wt is not None else "None",
                "R-Squared": round(r2, 3),
                "Top Driver 1": top3[0] if len(top3) > 0 else "N/A",
                "Top Driver 2": top3[1] if len(top3) > 1 else "N/A",
                "Top Driver 3": top3[2] if len(top3) > 2 else "N/A",
                "Total Feature Count": len(h_feats)
            })
            
            h_dates = pd.date_range(FORECAST_ORIGIN + pd.DateOffset(months=1), tgt_m, freq="MS")
            run_up_sh = np.mean([(d >= RUN_UP_START and d <= RUN_UP_END) for d in h_dates])
            crash_sh = np.mean([(d >= CRASH_START and d <= CRASH_END) for d in h_dates])
            govt_subsidy_act = np.mean([(d >= SUBSIDY_START and d <= SUBSIDY_END) for d in h_dates])
            festive_flag = 1.0 if m_num in [8, 9, 10, 11] else 0.0
            
            # Predict for active districts
            dist_preds = []
            for d in active_districts:
                rate_t = piv_r.loc[FORECAST_ORIGIN, d] if (d in piv_r.columns and pd.notna(piv_r.loc[FORECAST_ORIGIN, d])) else st_val
                
                diff1 = (rate_t - piv_r.loc[months[t_idx-1], d]) if (t_idx >= 1 and pd.notna(piv_r.loc[months[t_idx-1], d])) else 0.0
                diff3 = (rate_t - piv_r.loc[months[t_idx-3], d]) if (t_idx >= 3 and pd.notna(piv_r.loc[months[t_idx-3], d])) else 0.0
                diff6 = (rate_t - piv_r.loc[months[t_idx-6], d]) if (t_idx >= 6 and pd.notna(piv_r.loc[months[t_idx-6], d])) else 0.0
                diff12 = (rate_t - piv_r.loc[months[t_idx-12], d]) if (t_idx >= 12 and pd.notna(piv_r.loc[months[t_idx-12], d])) else 0.0
                
                spread_st = (rate_t - st_val) if pd.notna(st_val) else 0.0
                base_ltr_d = piv_base_ltr.loc[FORECAST_ORIGIN, d] if (d in piv_base_ltr.columns and pd.notna(piv_base_ltr.loc[FORECAST_ORIGIN, d])) else macro.loc[FORECAST_ORIGIN, "state_base_rs_ltr"]
                dairy_gross_margin = gross_rev_per_ltr_t - base_ltr_d
                
                # Fetch weather for district at origin
                d_row = dist_df[(dist_df["Month"] == FORECAST_ORIGIN) & (dist_df["District"] == d)]
                avg_temp = d_row["avg_temp"].values[0] if ("avg_temp" in d_row and len(d_row) > 0) else 30.0
                thi = d_row["thi"].values[0] if ("thi" in d_row and len(d_row) > 0) else 80.0
                
                feat_dict = {
                    "diff1": diff1, "diff3": diff3, "diff6": diff6, "diff12": diff12,
                    "st_diff1": st_d1, "st_diff3": st_d3, "st_diff6": st_d6, "st_diff12": st_d12,
                    "spread_st": spread_st,
                    "smp_ch3": smp_ch3, "smp_ch6": smp_ch6,
                    "ghee_ch3": ghee_ch3, "butter_ch3": butter_ch3,
                    "cpi_ch3": cpi_ch3, "feed_ch3": feed_ch3,
                    "nielsen_curd_ch3": n_curd, "nielsen_bev_ch3": n_bev, "nielsen_paneer_ch3": n_paneer,
                    "crude_ch3": crude_ch3, "dairy_gross_margin_spread": dairy_gross_margin,
                    "avg_temp": avg_temp, "thi": thi,
                    "festive_demand_flag": festive_flag, "govt_subsidy_active": govt_subsidy_act,
                    "sin_m": np.sin(2.0 * np.pi * m_num / 12.0),
                    "cos_m": np.cos(2.0 * np.pi * m_num / 12.0),
                    "tgt_summer": 1.0 if m_num in [3, 4, 5] else 0.0,
                    "tgt_monsoon": 1.0 if m_num in [6, 7, 8, 9] else 0.0,
                    "run_up_share": run_up_sh, "crash_share": crash_sh
                }
                
                X_d = pd.DataFrame([feat_dict])[h_feats]
                X_d_imp = imputer.transform(X_d)
                X_d_scl = scaler.transform(X_d_imp)
                
                delta_pred = float(ridge.predict(X_d_scl)[0])
                shrink_factor = s1 if h <= 3 else s2
                delta_pred = delta_pred * shrink_factor
                
                proj_rate = rate_t + delta_pred
                w = vol_weights.get(d, 1.0)
                dist_preds.append((proj_rate, w))
                
                forecast_rows.append({
                    "Milk Type": mt,
                    "Forecast Horizon": f"N+{h}",
                    "Target Month": tgt_m.strftime("%Y-%m-%d"),
                    "Quarter": "Q1" if h <= 3 else "Q2",
                    "District": d,
                    "Rate Jun-26 (t)": round(rate_t, 2),
                    "Forecast Rate": round(proj_rate, 2),
                    "Delta from Origin": round(delta_pred, 2),
                    "Lower 80% Bound (-margin)": round(proj_rate - margin_80, 2),
                    "Upper 80% Bound (+margin)": round(proj_rate + margin_80, 2),
                    "Uncertainty Margin": f"+/- Rs {margin_80:.2f}"
                })
                
    df_fcst = pd.DataFrame(forecast_rows)
    df_specs = pd.DataFrame(specs_rows)
    
    # State-level Quarterly Projections
    state_quarterly = []
    for mt in ["COW", "BUFFALO"]:
        mt_df = df_fcst[df_fcst["Milk Type"] == mt]
        margin_80 = margins_dict.get((mt, "Tuned Ridge (DEV Locked)"), 9.49 if mt == "COW" else 24.72)
        for q in ["Q1", "Q2"]:
            q_df = mt_df[mt_df["Quarter"] == q]
            if len(q_df) > 0:
                mean_fcst = q_df["Forecast Rate"].mean()
                mean_t = q_df["Rate Jun-26 (t)"].mean()
                state_quarterly.append({
                    "Milk Type": mt,
                    "Quarter": q,
                    "Period": "Jul-Sep 2026" if q == "Q1" else "Oct-Dec 2026",
                    "Units": "Rs/kg TS" if mt == "COW" else "Rs/kg FAT",
                    "State Origin Baseline (Jun-26)": round(mean_t, 2),
                    "Projected Quarter Rate": round(mean_fcst, 2),
                    "Projected Change (Delta)": round(mean_fcst - mean_t, 2),
                    "Empirical Lower 80%": round(mean_fcst - margin_80, 2),
                    "Empirical Upper 80%": round(mean_fcst + margin_80, 2),
                    "Confidence Interval": f"+/- Rs {margin_80:.2f}"
                })
    df_st_q = pd.DataFrame(state_quarterly)
    
    print("\n====================================================================")
    print("STATE-LEVEL QUARTERLY PROCUREMENT PRICE PROJECTIONS (TELANGANA DISTRICT):")
    print("====================================================================")
    print(df_st_q[["Milk Type", "Quarter", "Period", "State Origin Baseline (Jun-26)", "Projected Quarter Rate", "Projected Change (Delta)", "Confidence Interval"]])
    
    # Save Final Forecasts
    try:
        with pd.ExcelWriter(FORECAST_REPORT, engine="openpyxl") as writer:
            df_st_q.to_excel(writer, sheet_name="State_Quarterly_Summary", index=False)
            df_fcst.to_excel(writer, sheet_name="District_Forecasts", index=False)
        print(f"\nFinal forecast workbook saved to: {FORECAST_REPORT}")
    except PermissionError:
        alt_fcst = BASE_DIR / "Final_Forecast_Telangana_District_Jul_Dec_2026_new.xlsx"
        with pd.ExcelWriter(alt_fcst, engine="openpyxl") as writer:
            df_st_q.to_excel(writer, sheet_name="State_Quarterly_Summary", index=False)
            df_fcst.to_excel(writer, sheet_name="District_Forecasts", index=False)
        print(f"\nFinal forecast workbook (alt) saved to: {alt_fcst}")
        
    try:
        with pd.ExcelWriter(MODEL_EXPLANATION_REPORT, engine="openpyxl") as writer:
            df_specs.to_excel(writer, sheet_name="Horizon_Specifications", index=False)
        print(f"Model specifications report saved to: {MODEL_EXPLANATION_REPORT}")
    except PermissionError:
        alt_specs = BASE_DIR / "Horizon_Models_Telangana_District_Report_new.xlsx"
        with pd.ExcelWriter(alt_specs, engine="openpyxl") as writer:
            df_specs.to_excel(writer, sheet_name="Horizon_Specifications", index=False)
        print(f"Model specifications report (alt) saved to: {alt_specs}")

    return df_st_q, df_fcst, df_specs

if __name__ == "__main__":
    run_production_forecast()
