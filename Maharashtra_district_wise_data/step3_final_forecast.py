# ==============================================================================
# STEP 3: FINAL PRODUCTION FORECAST & HORIZON MODELS EXPLANABILITY REPORT (DISTRICT LEVEL)
# ==============================================================================
# Unified Production Pipeline:
# 1. Imports from config.py (centralized paths & locked parameters).
# 2. Honest uncertainty intervals: Replaces fake hardcoded numbers with TRUE
#    Empirical 80% Residual Intervals from the 2025 multi-holdout backtest.
# 3. Trains the 6 horizon models on all historical data up to origin (June 2026).
# 4. Generates district-level and state-level monthly and quarterly projections.
# 5. Automatically generates the Model Specifications & Explainability Report
#    (standardized beta weights, R-squared, top 3 economic drivers per horizon).
# Outputs:
#   - Final_Forecast_District_Jul_Dec_2026.xlsx
#   - Horizon_Models_District_Report.xlsx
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
    
    # State volume-weighted series strictly up to each month t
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
    
    tdf = pd.read_csv(CLEAN_TRAIN_FILE)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])
    
    if not BACKTEST_REPORT.exists():
        raise FileNotFoundError(f"Backtest report not found at {BACKTEST_REPORT}. Please run step2_backtest.py first!")
    
    df_backtest_summary = pd.read_excel(BACKTEST_REPORT, sheet_name="Summary_and_Batches", skiprows=1, nrows=16)
    margins_dict = {}
    for _, row in df_backtest_summary.iterrows():
        key = (row["Milk Type"].upper(), row["Model"])
        margins_dict[key] = row["Empirical 80% Residual Margin"]
        
    return dist_df, macro, piv_cow_r, piv_buf_r, piv_cow_v, piv_buf_v, piv_base_ltr, tdf, s_cow, s_buf, margins_dict

def build_forecast_feature_row(macro: pd.DataFrame, piv_r: pd.DataFrame, piv_base_ltr: pd.DataFrame,
                               s_series: pd.Series, origin_month: pd.Timestamp,
                               h: int, district: str, mt: str) -> dict:
    rate_t = piv_r.loc[origin_month, district]
    months = sorted(piv_r.index)
    t_idx = months.index(origin_month)
    tgt_m = FORECAST_MONTHS[h-1]
    m_num = tgt_m.month
    
    # 1. District Momentum at origin_month
    diff1 = (rate_t - piv_r.loc[months[t_idx-1], district]) if (t_idx >= 1 and pd.notna(piv_r.loc[months[t_idx-1], district])) else np.nan
    diff3 = (rate_t - piv_r.loc[months[t_idx-3], district]) if (t_idx >= 3 and pd.notna(piv_r.loc[months[t_idx-3], district])) else np.nan
    diff6 = (rate_t - piv_r.loc[months[t_idx-6], district]) if (t_idx >= 6 and pd.notna(piv_r.loc[months[t_idx-6], district])) else np.nan
    diff12 = (rate_t - piv_r.loc[months[t_idx-12], district]) if (t_idx >= 12 and pd.notna(piv_r.loc[months[t_idx-12], district])) else np.nan
    
    # 2. Volume-Weighted State Momentum at origin_month
    st_val = s_series.loc[origin_month] if origin_month in s_series.index else rate_t
    s_idx = list(s_series.index).index(origin_month) if origin_month in s_series.index else -1
    st_diff1 = (st_val - s_series.iloc[s_idx - 1]) if s_idx >= 1 else 0.0
    st_diff3 = (st_val - s_series.iloc[s_idx - 3]) if s_idx >= 3 else 0.0
    st_diff6 = (st_val - s_series.iloc[s_idx - 6]) if s_idx >= 6 else 0.0
    st_diff12 = (st_val - s_series.iloc[s_idx - 12]) if s_idx >= 12 else 0.0
    
    spread_st = (rate_t - st_val) if pd.notna(st_val) else 0.0
    
    # 3. Macro Drivers at origin_month
    m_months = list(macro.index)
    m_idx = m_months.index(origin_month) if origin_month in m_months else -1
    
    smp_t = macro.loc[origin_month, "smp_price"] if "smp_price" in macro.columns else 0.0
    smp_ch3 = ((smp_t / macro.loc[m_months[m_idx-3], "smp_price"] - 1.0) * 100.0) if m_idx >= 3 else 0.0
    smp_ch6 = ((smp_t / macro.loc[m_months[m_idx-6], "smp_price"] - 1.0) * 100.0) if m_idx >= 6 else 0.0
    
    ghee_t = macro.loc[origin_month, "ghee_price"] if "ghee_price" in macro.columns else 0.0
    ghee_ch3 = ((ghee_t / macro.loc[m_months[m_idx-3], "ghee_price"] - 1.0) * 100.0) if m_idx >= 3 else 0.0
    
    butter_t = macro.loc[origin_month, "butter_price"] if "butter_price" in macro.columns else 0.0
    butter_ch3 = ((butter_t / macro.loc[m_months[m_idx-3], "butter_price"] - 1.0) * 100.0) if m_idx >= 3 else 0.0
    
    cpi_t = macro.loc[origin_month, "cpi"] if "cpi" in macro.columns else 0.0
    cpi_ch3 = ((cpi_t / macro.loc[m_months[m_idx-3], "cpi"] - 1.0) * 100.0) if m_idx >= 3 else 0.0
    
    feed_t = macro.loc[origin_month, "soybean_meal_price"] if "soybean_meal_price" in macro.columns else 0.0
    feed_ch3 = ((feed_t / macro.loc[m_months[m_idx-3], "soybean_meal_price"] - 1.0) * 100.0) if m_idx >= 3 else 0.0
    
    fb_t = macro.loc[origin_month, "feed_bag_price"] if "feed_bag_price" in macro.columns else 0.0
    feed_bag_ch3 = ((fb_t / macro.loc[m_months[m_idx-3], "feed_bag_price"] - 1.0) * 100.0) if m_idx >= 3 else 0.0
    feed_bag_ch6 = ((fb_t / macro.loc[m_months[m_idx-6], "feed_bag_price"] - 1.0) * 100.0) if m_idx >= 6 else 0.0
    
    crude_t = macro.loc[origin_month, "indian_crude_basket_inr_per_bbl"] if "indian_crude_basket_inr_per_bbl" in macro.columns else 0.0
    crude_ch3 = ((crude_t / macro.loc[m_months[m_idx-3], "indian_crude_basket_inr_per_bbl"] - 1.0) * 100.0) if m_idx >= 3 else 0.0
    
    gross_rev_per_ltr_t = (0.085 * smp_t) + (0.045 * butter_t)
    base_ltr_d = piv_base_ltr.loc[origin_month, district] if (district in piv_base_ltr.columns and pd.notna(piv_base_ltr.loc[origin_month, district])) else macro.loc[origin_month, "state_base_rs_ltr"]
    dairy_gross_margin = gross_rev_per_ltr_t - base_ltr_d
    
    # 4. Calendar & Seasonal features for horizon h
    festive_flag = 1.0 if m_num in [8, 9, 10, 11] else 0.0
    
    return {
        "diff1": diff1, "diff3": diff3, "diff6": diff6, "diff12": diff12,
        "st_diff1": st_diff1, "st_diff3": st_diff3, "st_diff6": st_diff6, "st_diff12": st_diff12,
        "spread_st": spread_st,
        "smp_ch3": smp_ch3,
        "smp_ch6": smp_ch6,
        "ghee_ch3": ghee_ch3,
        "butter_ch3": butter_ch3,
        "cpi_ch3": cpi_ch3,
        "feed_ch3": feed_ch3,
        "feed_bag_ch3": feed_bag_ch3,
        "feed_bag_ch6": feed_bag_ch6,
        "crude_ch3": crude_ch3,
        "dairy_gross_margin_spread": dairy_gross_margin,
        "festive_demand_flag": festive_flag,
        "govt_subsidy_active": 0.0,
        "sin_m": np.sin(2.0 * np.pi * m_num / 12.0),
        "cos_m": np.cos(2.0 * np.pi * m_num / 12.0),
        "tgt_summer": 1.0 if m_num in [3, 4, 5] else 0.0,
        "tgt_monsoon": 1.0 if m_num in [6, 7, 8, 9] else 0.0,
        "run_up_share": 0.0,
        "crash_share": 0.0
    }

def run_forecast_and_explanations():
    print("====================================================================")
    print("STARTING DISTRICT PRODUCTION FORECAST & EXPLAINABILITY REPORT")
    print(f"Forecast Origin: {FORECAST_ORIGIN.strftime('%Y-%m-%d')}")
    print("====================================================================")
    
    dist_df, macro, piv_cow_r, piv_buf_r, piv_cow_v, piv_buf_v, piv_base_ltr, tdf, s_cow, s_buf, margins_dict = load_data_and_margins()
    latest_month = piv_cow_r.index.max()
    print(f"Latest observed history: {latest_month.strftime('%Y-%m-%d')}")
    
    forecast_rows = []
    model_summary_rows = []
    feature_weight_rows = []
    weather_scen_rows = []

    # 5-Year Historical Weather Stats (last 60 months up to latest_month)
    weather_hist = dist_df.groupby("Month")[["thi", "avg_temp", "total_precipitation"]].mean().sort_index()
    weather_hist = weather_hist.loc[weather_hist.index <= latest_month].tail(60).copy()
    weather_hist["m"] = weather_hist.index.month
    w_stats = weather_hist.groupby("m").agg(
        thi_mean=("thi", "mean"), thi_low=("thi", "min"), thi_high=("thi", "max"),
        temp_mean=("avg_temp", "mean"), temp_low=("avg_temp", "min"), temp_high=("avg_temp", "max"),
        rain_mean=("total_precipitation", "mean"), rain_low=("total_precipitation", "max"), rain_high=("total_precipitation", "min"),
    )
    
    # Classify districts up to latest_month
    hist_latest = dist_df[dist_df["Month"] <= latest_month]
    dist_species = {}
    for d, d_grp in hist_latest.groupby("District"):
        cow_q = d_grp["Cow Qty (Ltr)"].sum()
        buf_q = d_grp["Buffalo Qty (Ltr)"].sum()
        dist_species[d] = "COW" if (cow_q >= buf_q or buf_q == 0) else "BUFFALO"
        
    for mt in ["COW", "BUFFALO"]:
        cfg = MODEL_PARAMS[mt]
        alpha_val = cfg["alpha"]
        rec_wt = cfg["recency"]
        horizon_feats_map = cfg["horizon_feats"]
        
        piv_r = piv_cow_r if mt == "COW" else piv_buf_r
        piv_v = piv_cow_v if mt == "COW" else piv_buf_v
        s_series = s_cow if mt == "COW" else s_buf
        mt_tdf = tdf[tdf["milk_type"] == mt].copy()
        
        # Active districts with history in latest 3 months and classified as mt
        active_districts = [
            d for d, sp in dist_species.items()
            if sp == mt and d in piv_r.columns and piv_r.iloc[-3:, piv_r.columns.get_loc(d)].notna().all()
        ]
        latest_weights = piv_v.loc[latest_month, active_districts].fillna(1.0).to_dict() if latest_month in piv_v.index else {d: 1.0 for d in active_districts}
        
        for h in range(1, 7):
            tgt_m = FORECAST_MONTHS[h-1]
            ws = w_stats.loc[tgt_m.month]
            h_feats = horizon_feats_map[h] + [c for c in ["tgt_thi", "tgt_precip"] if c not in horizon_feats_map[h]]
            missing = [f for f in h_feats if f not in mt_tdf.columns]
            if missing:
                raise ValueError(f"Error in {mt} N+{h}: Required features {missing} are missing from training table!")
            
            # Train model on all historical observations for horizon h
            train = mt_tdf[(mt_tdf["horizon"] == h) & mt_tdf["target"].notna()].copy()
            age = (latest_month - train["target_month"]).dt.days / 30.4
            sample_weight = np.exp(-np.log(2.0) * age / rec_wt) if rec_wt is not None else np.ones(len(train))
            
            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            scaler = StandardScaler()
            ridge = Ridge(alpha=alpha_val)
            
            X_imp = imputer.fit_transform(train[h_feats])
            X_scaled = scaler.fit_transform(X_imp)
            ridge.fit(X_scaled, train["target"], sample_weight=sample_weight)
            
            # Extract Model Specification & Driver Weights
            coefs = ridge.coef_
            intercept = ridge.intercept_
            r2 = ridge.score(X_scaled, train["target"], sample_weight=sample_weight)
            df_feat = pd.DataFrame({
                "Feature": h_feats,
                "Standardized_Weight": coefs,
                "Abs_Weight": np.abs(coefs)
            }).sort_values("Abs_Weight", ascending=False).reset_index(drop=True)
            top3 = ", ".join([f"{r['Feature']} ({r['Standardized_Weight']:+.2f})" for _, r in df_feat.head(3).iterrows()])
            
            model_summary_rows.append({
                "Milk Type": mt.title(),
                "Horizon": f"N+{h}",
                "Training Samples": len(train),
                "Regularization Alpha": alpha_val,
                "Recency Half-Life": f"{rec_wt} months" if rec_wt is not None else "None",
                "Model R-Squared": round(r2, 3),
                "Intercept (Baseline Delta)": round(intercept, 2),
                "Top 3 Economic Drivers": top3
            })
            for rank, (_, r) in enumerate(df_feat.iterrows(), 1):
                feature_weight_rows.append({
                    "Milk Type": mt.title(),
                    "Horizon": f"N+{h}",
                    "Rank": rank,
                    "Feature": r["Feature"],
                    "Standardized Beta Weight": round(r["Standardized_Weight"], 4),
                    "Direction": "Positive Impact" if r["Standardized_Weight"] > 0 else "Negative Impact"
                })
            
            # Predict for each active district at origin
            unit_label = "Rs/kg TS" if mt == "COW" else "Rs/kg FAT"
            margin_80 = margins_dict.get((mt, f"N+{h}"), 5.0)
            
            base_rows = []
            rates_t = []
            wts_list = []
            for d in active_districts:
                feat_dict = build_forecast_feature_row(macro, piv_r, piv_base_ltr, s_series, latest_month, h, d, mt)
                feat_dict["tgt_thi"] = ws["thi_mean"]
                feat_dict["tgt_precip"] = ws["rain_mean"]
                base_rows.append(feat_dict)
                X_d = pd.DataFrame([feat_dict])[h_feats]
                X_d_imp = imputer.transform(X_d)
                X_d_scaled = scaler.transform(X_d_imp)
                
                pred_delta = ridge.predict(X_d_scaled)[0]
                rate_t = piv_r.loc[latest_month, d]
                base_forecast = rate_t + pred_delta
                rates_t.append(rate_t)
                wts_list.append(latest_weights.get(d, 1.0))
                
                forecast_rows.append({
                    "Milk Type": mt.title(),
                    "Unit": unit_label,
                    "District": d,
                    "Origin Month": latest_month.strftime("%Y-%m-%d"),
                    "Target Month": tgt_m.strftime("%Y-%m-%d"),
                    "Horizon": f"N+{h}",
                    "Quarter": "Q1 (Jul-Sep 2026)" if h <= 3 else "Q2 (Oct-Dec 2026)",
                    "Latest Observed Rate (Jun-26)": round(rate_t, 2),
                    "Predicted Change": round(pred_delta, 2),
                    "Base Forecast Rate": round(base_forecast, 2),
                    "Empirical 80% Lower Bound": round(base_forecast - margin_80, 2),
                    "Empirical 80% Upper Bound": round(base_forecast + margin_80, 2),
                    "Volume Weight": latest_weights.get(d, 1.0)
                })

            # Weather Scenario Sensitivity from the exact same model (5-Yr Avg = Base Forecast)
            wts_arr = np.array(wts_list)
            rates_arr = np.array(rates_t)
            scen_preds = {}
            for scen_name, thi_v, rain_v in [
                ("avg", ws["thi_mean"], ws["rain_mean"]),
                ("low", ws["thi_low"], ws["rain_low"]),
                ("high", ws["thi_high"], ws["rain_high"]),
            ]:
                X_s = pd.DataFrame(base_rows)
                X_s["tgt_thi"] = thi_v
                X_s["tgt_precip"] = rain_v
                deltas = ridge.predict(scaler.transform(imputer.transform(X_s[h_feats])))
                scen_preds[scen_name] = float(np.average(rates_arr + deltas, weights=wts_arr))
            weather_scen_rows.append({
                "Milk Type": mt.title(),
                "Horizon": f"N+{h}",
                "Target Month": tgt_m.strftime("%Y-%m-%d"),
                "Unit": unit_label,
                "5-Yr Avg THI": round(ws["thi_mean"], 2),
                "Lower THI (Cool/Wet)": round(ws["thi_low"], 2),
                "Upper THI (Heat/Dry)": round(ws["thi_high"], 2),
                "5-Yr Avg Rain (mm)": round(ws["rain_mean"], 1),
                "Forecast (5-Yr Avg Weather)": round(scen_preds["avg"], 2),
                "Forecast (Lower Band - Cool/Wet)": round(scen_preds["low"], 2),
                "Forecast (Upper Band - Heat/Dry)": round(scen_preds["high"], 2),
                "Weather Sensitivity Spread": round(scen_preds["high"] - scen_preds["low"], 2),
            })
                
    df_fc = pd.DataFrame(forecast_rows)
    
    # State-level Aggregations
    state_summary = []
    for (mt, q, tm), grp in df_fc.groupby(["Milk Type", "Quarter", "Target Month"]):
        wts = grp["Volume Weight"]
        w_rate_t = np.average(grp["Latest Observed Rate (Jun-26)"], weights=wts)
        w_pred = np.average(grp["Base Forecast Rate"], weights=wts)
        w_low = np.average(grp["Empirical 80% Lower Bound"], weights=wts)
        w_high = np.average(grp["Empirical 80% Upper Bound"], weights=wts)
        unit = grp["Unit"].iloc[0]
        
        state_summary.append({
            "Milk Type": mt,
            "Quarter": q,
            "Target Month": tm,
            "Unit": unit,
            "Active Districts": len(grp),
            "State Wtd Baseline Rate (Jun-26)": round(w_rate_t, 2),
            "State Wtd Forecast Rate": round(w_pred, 2),
            "Projected Change": round(w_pred - w_rate_t, 2),
            "80% Lower Bound": round(w_low, 2),
            "80% Upper Bound": round(w_high, 2)
        })
    df_state = pd.DataFrame(state_summary)
    
    # Quarterly Summary
    q_summary = []
    for (mt, q), grp in df_fc.groupby(["Milk Type", "Quarter"]):
        wts = grp["Volume Weight"]
        w_rate_t = np.average(grp["Latest Observed Rate (Jun-26)"], weights=wts)
        w_pred = np.average(grp["Base Forecast Rate"], weights=wts)
        w_low = np.average(grp["Empirical 80% Lower Bound"], weights=wts)
        w_high = np.average(grp["Empirical 80% Upper Bound"], weights=wts)
        unit = grp["Unit"].iloc[0]
        
        q_summary.append({
            "Milk Type": mt,
            "Quarter": q,
            "Unit": unit,
            "State Wtd Baseline Rate (Jun-26)": round(w_rate_t, 2),
            "Quarterly Wtd Forecast Rate": round(w_pred, 2),
            "Projected Change": round(w_pred - w_rate_t, 2),
            "Quarterly 80% Lower Bound": round(w_low, 2),
            "Quarterly 80% Upper Bound": round(w_high, 2)
        })
    df_q = pd.DataFrame(q_summary)
    
    df_weather_scen = pd.DataFrame(weather_scen_rows)

    # Write Final Forecast Excel
    with pd.ExcelWriter(FORECAST_REPORT, engine="openpyxl") as writer:
        df_q.to_excel(writer, sheet_name="Quarterly_Summary", index=False)
        df_state.to_excel(writer, sheet_name="State_Monthly_Summary", index=False)
        df_fc.to_excel(writer, sheet_name="District_Level_Forecasts", index=False)
        df_weather_scen.to_excel(writer, sheet_name="Weather_Scenarios", index=False)
        
    print(f"Final district forecast successfully saved to: {FORECAST_REPORT}")
    
    # Write Horizon Models Report Excel
    df_models = pd.DataFrame(model_summary_rows)
    df_weights = pd.DataFrame(feature_weight_rows)
    with pd.ExcelWriter(MODEL_EXPLANATION_REPORT, engine="openpyxl") as writer:
        df_models.to_excel(writer, sheet_name="Horizon_Models_Summary", index=False)
        df_weights.to_excel(writer, sheet_name="Feature_Weights_Detail", index=False)
        
    print(f"Horizon models explanation report successfully saved to: {MODEL_EXPLANATION_REPORT}")
    
    print("\n=== FINAL FORECAST STATE QUARTERLY SUMMARY (DISTRICT LEVEL) ===")
    print(df_q.to_string(index=False))

def main():
    run_forecast_and_explanations()

if __name__ == "__main__":
    main()
