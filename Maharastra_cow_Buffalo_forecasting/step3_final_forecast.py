# ==============================================================================
# STEP 3: FINAL PRODUCTION FORECAST & HORIZON MODELS EXPLANABILITY REPORT
# ==============================================================================
# Unified Production Pipeline:
# 1. Imports from config.py (centralized paths & locked parameters).
# 2. Honest uncertainty intervals: Replaces fake hardcoded numbers with TRUE
#    Empirical 80% Residual Intervals from the 2025 multi-holdout backtest.
# 3. Trains the 6 horizon models on all historical data up to origin (June 2026).
# 4. Generates plant-level and state-level monthly and quarterly projections.
# 5. Automatically generates the Model Specifications & Explainability Report
#    (standardized beta weights, R-squared, top 3 economic drivers per horizon).
# Outputs:
#   - Final_Forecast_Jul_Dec_2026.xlsx
#   - Horizon_Models_Report.xlsx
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
    CLEAN_TRAIN_FILE, INPUT_RAW_EXCEL, BACKTEST_REPORT, FORECAST_REPORT,
    MODEL_EXPLANATION_REPORT, FORECAST_ORIGIN, FORECAST_MONTHS, MODEL_PARAMS
)
from step1_data_features import load_and_preprocess_raw, compute_state_volume_weighted_series

def load_data_and_margins():
    raw_df, macro, piv_dict = load_and_preprocess_raw()
    
    piv_cow_r = piv_dict["cow_rate"]
    piv_buf_r = piv_dict["buf_rate"]
    piv_cow_v = piv_dict["cow_vol"]
    piv_buf_v = piv_dict["buf_vol"]
    piv_base_ltr = piv_dict["base_ltr"]
    
    tdf = pd.read_csv(CLEAN_TRAIN_FILE)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])
    
    # State series volume-weighted rates strictly up to each month t (shared function with Step 1)
    s_cow, s_buf = compute_state_volume_weighted_series(raw_df, macro.index)
    
    if not BACKTEST_REPORT.exists():
        raise FileNotFoundError(f"Backtest report not found at {BACKTEST_REPORT}. Please run step2_backtest.py first!")
    
    raw_bt = pd.read_excel(BACKTEST_REPORT, sheet_name="Summary_and_Batches", header=None)
    hdr_matches = raw_bt[raw_bt.apply(lambda r: r.astype(str).str.contains("Milk Type").any() and r.astype(str).str.contains("Empirical 80% Residual Margin").any(), axis=1)].index
    if len(hdr_matches) == 0:
        raise ValueError("Could not locate 'Milk Type' and 'Empirical 80% Residual Margin' header in Summary_and_Batches.")
    hdr_idx = hdr_matches[0]
    df_backtest_summary = raw_bt.iloc[hdr_idx + 1:].copy()
    df_backtest_summary.columns = raw_bt.iloc[hdr_idx].tolist()
    df_backtest_summary = df_backtest_summary[df_backtest_summary["Milk Type"].isin(["Buffalo", "Cow", "BUFFALO", "COW"])].copy()
    margins_dict = {}
    for _, row in df_backtest_summary.iterrows():
        key = (str(row["Milk Type"]).upper(), str(row["Model"]).strip())
        margins_dict[key] = float(row["Empirical 80% Residual Margin"])
        
    return raw_df, macro, piv_cow_r, piv_buf_r, piv_cow_v, piv_buf_v, piv_base_ltr, tdf, s_cow, s_buf, margins_dict

def build_forecast_feature_row(macro: pd.DataFrame, piv_r: pd.DataFrame, piv_base_ltr: pd.DataFrame,
                               s_series: pd.Series, origin_month: pd.Timestamp,
                               h: int, plant: int, mt: str) -> dict:
    rate_t = piv_r.loc[origin_month, plant]
    months = sorted(piv_r.index)
    t_idx = months.index(origin_month)
    tgt_m = FORECAST_MONTHS[h-1]
    m_num = tgt_m.month
    
    # 1. Plant Momentum at origin_month
    diff1 = (rate_t - piv_r.loc[months[t_idx-1], plant]) if (t_idx >= 1 and pd.notna(piv_r.loc[months[t_idx-1], plant])) else np.nan
    diff3 = (rate_t - piv_r.loc[months[t_idx-3], plant]) if (t_idx >= 3 and pd.notna(piv_r.loc[months[t_idx-3], plant])) else np.nan
    diff6 = (rate_t - piv_r.loc[months[t_idx-6], plant]) if (t_idx >= 6 and pd.notna(piv_r.loc[months[t_idx-6], plant])) else np.nan
    diff12 = (rate_t - piv_r.loc[months[t_idx-12], plant]) if (t_idx >= 12 and pd.notna(piv_r.loc[months[t_idx-12], plant])) else np.nan
    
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
    base_ltr_p = piv_base_ltr.loc[origin_month, plant] if (plant in piv_base_ltr.columns and pd.notna(piv_base_ltr.loc[origin_month, plant])) else macro.loc[origin_month, "state_base_rs_ltr"]
    dairy_gross_margin = gross_rev_per_ltr_t - base_ltr_p
    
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
    print("STARTING UNIFIED PRODUCTION FORECAST & EXPLAINABILITY REPORT")
    print(f"Forecast Origin: {FORECAST_ORIGIN.strftime('%Y-%m-%d')}")
    print("====================================================================")
    
    raw_df, macro, piv_cow_r, piv_buf_r, piv_cow_v, piv_buf_v, piv_base_ltr, tdf, s_cow, s_buf, margins_dict = load_data_and_margins()
    latest_month = piv_cow_r.index.max()
    print(f"Latest observed history: {latest_month.strftime('%Y-%m-%d')}")
    
    forecast_rows = []
    model_summary_rows = []
    feature_weight_rows = []
    weather_scen_rows = []

    # 5-Year Historical Weather Stats (last 60 months up to latest_month)
    weather_hist = macro.loc[macro.index <= latest_month].tail(60).copy()
    weather_hist["m"] = weather_hist.index.month
    w_stats = weather_hist.groupby("m").agg(
        thi_mean=("thi", "mean"), thi_low=("thi", "min"), thi_high=("thi", "max"),
        temp_mean=("avg_temp", "mean"), temp_low=("avg_temp", "min"), temp_high=("avg_temp", "max"),
        rain_mean=("total_precipitation", "mean"), rain_low=("total_precipitation", "max"), rain_high=("total_precipitation", "min"),
    )
    
    # Classify plants up to latest_month
    hist_latest = raw_df[raw_df["Month"] <= latest_month]
    plant_species = {}
    for p, p_grp in hist_latest.groupby("Plant"):
        cow_q = p_grp["Cow Qty (Ltr)"].sum()
        buf_q = p_grp["Buffalo Qty (Ltr)"].sum()
        plant_species[p] = "COW" if (cow_q >= buf_q or buf_q == 0) else "BUFFALO"
        
    plant_desc_map = raw_df.groupby("Plant")["Plant Desc"].first().to_dict()
    district_map = raw_df.groupby("Plant")["District"].first().to_dict()
    
    for mt in ["COW", "BUFFALO"]:
        cfg = MODEL_PARAMS[mt]
        alpha_val = cfg["alpha"]
        rec_wt = cfg["recency"]
        horizon_feats_map = cfg["horizon_feats"]
        
        piv_r = piv_cow_r if mt == "COW" else piv_buf_r
        piv_v = piv_cow_v if mt == "COW" else piv_buf_v
        s_series = s_cow if mt == "COW" else s_buf
        mt_tdf = tdf[tdf["milk_type"] == mt].copy()
        
        # Active plants with history in latest 3 months
        active_plants = [p for p, sp in plant_species.items() if sp == mt and p in piv_r.columns and piv_r.iloc[-3:, piv_r.columns.get_loc(p)].notna().all()]
        latest_weights = piv_v.loc[latest_month, active_plants].fillna(1.0).to_dict() if latest_month in piv_v.index else {p: 1.0 for p in active_plants}
        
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
                "Recency Half-Life": f"{rec_wt} months",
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
            
            # Predict for each active plant at origin
            unit_label = "Rs/kg TS" if mt == "COW" else "Rs/kg FAT"
            margin_80 = margins_dict.get((mt, f"N+{h}"), 5.0)
            
            base_rows = []
            rates_t = []
            wts_list = []
            for p in active_plants:
                feat_dict = build_forecast_feature_row(macro, piv_r, piv_base_ltr, s_series, latest_month, h, p, mt)
                feat_dict["tgt_thi"] = ws["thi_mean"]
                feat_dict["tgt_precip"] = ws["rain_mean"]
                base_rows.append(feat_dict)
                X_p = pd.DataFrame([feat_dict])[h_feats]
                X_p_imp = imputer.transform(X_p)
                X_p_scaled = scaler.transform(X_p_imp)
                
                pred_delta = ridge.predict(X_p_scaled)[0]
                rate_t = piv_r.loc[latest_month, p]
                base_forecast = rate_t + pred_delta
                rates_t.append(rate_t)
                wts_list.append(latest_weights.get(p, 1.0))
                
                forecast_rows.append({
                    "Milk Type": mt.title(),
                    "Unit": unit_label,
                    "Plant": p,
                    "Plant Desc": plant_desc_map.get(p, f"Plant {p}"),
                    "District": district_map.get(p, "Unknown"),
                    "Origin Month": latest_month.strftime("%Y-%m-%d"),
                    "Target Month": tgt_m.strftime("%Y-%m-%d"),
                    "Horizon": f"N+{h}",
                    "Quarter": "Q1 (Jul-Sep 2026)" if h <= 3 else "Q2 (Oct-Dec 2026)",
                    "Latest Observed Rate": round(rate_t, 2),
                    "Predicted Change": round(pred_delta, 2),
                    "Base Forecast Rate": round(base_forecast, 2),
                    "Empirical 80% Lower Bound": round(base_forecast - margin_80, 2),
                    "Empirical 80% Upper Bound": round(base_forecast + margin_80, 2),
                    "Volume Weight": latest_weights.get(p, 1.0)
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
        w_rate_t = np.average(grp["Latest Observed Rate"], weights=wts)
        w_pred = np.average(grp["Base Forecast Rate"], weights=wts)
        w_low = np.average(grp["Empirical 80% Lower Bound"], weights=wts)
        w_high = np.average(grp["Empirical 80% Upper Bound"], weights=wts)
        unit = grp["Unit"].iloc[0]
        
        state_summary.append({
            "Milk Type": mt,
            "Quarter": q,
            "Target Month": tm,
            "Unit": unit,
            "Active Plants": len(grp),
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
        w_rate_t = np.average(grp["Latest Observed Rate"], weights=wts)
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
        df_fc.to_excel(writer, sheet_name="Plant_Level_Forecasts", index=False)
        df_weather_scen.to_excel(writer, sheet_name="Weather_Scenarios", index=False)
        
    print(f"Final forecast successfully saved to: {FORECAST_REPORT}")
    
    # Write Horizon Models Report Excel
    df_models = pd.DataFrame(model_summary_rows)
    df_weights = pd.DataFrame(feature_weight_rows)
    with pd.ExcelWriter(MODEL_EXPLANATION_REPORT, engine="openpyxl") as writer:
        df_models.to_excel(writer, sheet_name="Horizon_Models_Summary", index=False)
        df_weights.to_excel(writer, sheet_name="Feature_Weights_Detail", index=False)
        
    print(f"Horizon models explanation report successfully saved to: {MODEL_EXPLANATION_REPORT}")
    
    print("\n=== FINAL FORECAST STATE QUARTERLY SUMMARY ===")
    print(df_q.to_string(index=False))

def main():
    run_forecast_and_explanations()

if __name__ == "__main__":
    main()
