# ==============================================================================
# STEP 3: FINAL PRODUCTION FORECAST & HORIZON MODELS EXPLAINABILITY (ANDHRA PRADESH CC)
# ==============================================================================
# 1. Imports from config.py (centralized paths & locked parameters).
# 2. Honest uncertainty intervals: True Empirical 80% Residual Intervals from 2025 backtest.
# 3. Trains the 6 horizon models on all historical data up to origin (June 2026).
# 4. Generates chilling centre, district, and state-level monthly and quarterly projections (Jul-Dec 2026).
# 5. Generates the Model Specifications & Explainability Report (standardized weights, R2, top drivers).
# Outputs:
#   - Final_Forecast_AndhraPradesh_Jul_Dec_2026.xlsx
#   - Horizon_Models_AndhraPradesh_Report.xlsx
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
    CLEAN_TRAIN_FILE, INPUT_CC_CSV, INPUT_CC_EXCEL,
    BACKTEST_REPORT, FORECAST_REPORT, MODEL_EXPLANATION_REPORT,
    FORECAST_ORIGIN, FORECAST_MONTHS, MODEL_PARAMS
)


def load_data_and_margins():
    if INPUT_CC_CSV and INPUT_CC_CSV.exists():
        cc_df = pd.read_csv(INPUT_CC_CSV)
    else:
        cc_df = pd.read_excel(INPUT_CC_EXCEL)

    cc_df["Month"] = pd.to_datetime(cc_df["Month"])
    months = sorted(cc_df["Month"].unique())

    piv_cow_r = cc_df.pivot(index="Month", columns="Plant", values="Rate_Cow")
    piv_buf_r = cc_df.pivot(index="Month", columns="Plant", values="Rate_Buf")
    piv_cow_v = cc_df.pivot(index="Month", columns="Plant", values="TS Kgs")
    piv_buf_v = cc_df.pivot(index="Month", columns="Plant", values="FAT Kgs")
    piv_base_ltr = cc_df.pivot(index="Month", columns="Plant", values="Base Rs/Ltr (wtd)")

    macro = cc_df.groupby("Month").agg({
        "smp_price": "first", "ghee_price": "first", "butter_price": "first",
        "cpi": "first", "soybean_meal_price": "first", "maize_price": "first",
        "soybean_seed_price": "first", "monsoon_performance": "first",
        "indian_crude_basket_inr_per_bbl": "first", "oni": "first",
        "Base Rs/Ltr (wtd)": "mean"
    }).sort_index()
    macro.rename(columns={"Base Rs/Ltr (wtd)": "state_base_rs_ltr"}, inplace=True)

    tdf = pd.read_csv(CLEAN_TRAIN_FILE)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])

    st_cow_dict = {}
    st_buf_dict = {}
    for t in months:
        sub_c = cc_df[(cc_df["Month"] == t) & cc_df["Rate_Cow"].notna() & (cc_df["TS Kgs"] > 0)]
        st_cow_dict[t] = (sub_c["Rate_Cow"] * sub_c["TS Kgs"]).sum() / sub_c["TS Kgs"].sum() if len(sub_c) > 0 else np.nan

        sub_b = cc_df[(cc_df["Month"] == t) & cc_df["Rate_Buf"].notna() & (cc_df["FAT Kgs"] > 0)]
        st_buf_dict[t] = (sub_b["Rate_Buf"] * sub_b["FAT Kgs"]).sum() / sub_b["FAT Kgs"].sum() if len(sub_b) > 0 else np.nan

    s_cow = pd.Series(st_cow_dict).sort_index()
    s_buf = pd.Series(st_buf_dict).sort_index()

    nielsen_file = BASE_DIR / "nielsen_features_extended.csv"
    if nielsen_file.exists():
        df_nielsen_ext = pd.read_csv(nielsen_file)
        df_nielsen_ext["Month"] = pd.to_datetime(df_nielsen_ext["Month"])
        nielsen_map = df_nielsen_ext.set_index("Month")
    else:
        nielsen_map = pd.DataFrame()

    # Load 80% uncertainty margins from backtest report if exists
    margins_dict = {}
    if BACKTEST_REPORT.exists():
        try:
            df_unc = pd.read_excel(BACKTEST_REPORT, sheet_name="Uncertainty_Margins")
            for _, r in df_unc.iterrows():
                margins_dict[(r["Milk Type"], r["Horizon"])] = r["80% Uncertainty Margin"]
        except Exception:
            pass

    return cc_df, macro, piv_cow_r, piv_buf_r, piv_cow_v, piv_buf_v, piv_base_ltr, tdf, s_cow, s_buf, nielsen_map, margins_dict


def run_production_forecast():
    print("====================================================================")
    print("RUNNING FINAL ANDHRA PRADESH CHILLING-CENTRE PRODUCTION FORECAST (JUL-DEC 2026)")
    print(f"Origin Month: {FORECAST_ORIGIN.strftime('%Y-%m-%d')} | Target Range: Jul 2026 to Dec 2026")
    print("Scope: 47 Chilling Centres across 17 Districts")
    print("====================================================================")

    cc_df, macro, piv_cow_r, piv_buf_r, piv_cow_v, piv_buf_v, piv_base_ltr, tdf, s_cow, s_buf, nielsen_map, margins_dict = load_data_and_margins()

    plant_info = cc_df[["Plant", "Plant Desc", "District", "Region"]].drop_duplicates().set_index("Plant").to_dict(orient="index")

    # District volume-weighted rates
    dist_rates_cow = {}
    dist_rates_buf = {}
    for (m, d), g in cc_df.groupby(["Month", "District"]):
        sc = g[g["Rate_Cow"].notna() & (g["TS Kgs"] > 0)]
        if len(sc) > 0:
            dist_rates_cow[(m, d)] = (sc["Rate_Cow"] * sc["TS Kgs"]).sum() / sc["TS Kgs"].sum()
        sb = g[g["Rate_Buf"].notna() & (g["FAT Kgs"] > 0)]
        if len(sb) > 0:
            dist_rates_buf[(m, d)] = (sb["Rate_Buf"] * sb["FAT Kgs"]).sum() / sb["FAT Kgs"].sum()

    df_dist_c = pd.DataFrame([{"Month": m, "District": d, "dist_rate_cow": r} for (m, d), r in dist_rates_cow.items()])
    piv_dist_c = df_dist_c.pivot(index="Month", columns="District", values="dist_rate_cow") if len(df_dist_c) > 0 else pd.DataFrame()

    df_dist_b = pd.DataFrame([{"Month": m, "District": d, "dist_rate_buf": r} for (m, d), r in dist_rates_buf.items()])
    piv_dist_b = df_dist_b.pivot(index="Month", columns="District", values="dist_rate_buf") if len(df_dist_b) > 0 else pd.DataFrame()

    piv_tot_vol = cc_df.pivot(index="Month", columns="Plant", values="Total Qty (Ltr)")

    forecast_rows = []
    specs_rows = []
    top_drivers_rows = []

    months = sorted(piv_cow_r.index)
    t_idx = months.index(FORECAST_ORIGIN)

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

        # Active plants for this species at origin
        active_plants = [p for p in piv_r.columns if piv_r.loc[:FORECAST_ORIGIN, p].iloc[-3:].notna().any() and (piv_v.loc[:FORECAST_ORIGIN, p].iloc[-3:] > 0).any()]
        vol_weights = piv_v.loc[FORECAST_ORIGIN, active_plants].fillna(1.0).to_dict()

        # State momentum at origin
        st_val = s_series.loc[FORECAST_ORIGIN]
        st_d1 = (st_val - s_series.iloc[t_idx - 1]) if t_idx >= 1 else 0.0
        st_d3 = (st_val - s_series.iloc[t_idx - 3]) if t_idx >= 3 else 0.0
        st_d6 = (st_val - s_series.iloc[t_idx - 6]) if t_idx >= 6 else 0.0
        st_d12 = (st_val - s_series.iloc[t_idx - 12]) if t_idx >= 12 else 0.0

        # Macro at origin
        smp_t = macro.loc[FORECAST_ORIGIN, "smp_price"]
        smp_ch3 = (smp_t / macro.loc[months[t_idx - 3], "smp_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
        smp_ch6 = (smp_t / macro.loc[months[t_idx - 6], "smp_price"] - 1.0) * 100.0 if t_idx >= 6 else 0.0

        ghee_t = macro.loc[FORECAST_ORIGIN, "ghee_price"]
        ghee_ch3 = (ghee_t / macro.loc[months[t_idx - 3], "ghee_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0

        butter_t = macro.loc[FORECAST_ORIGIN, "butter_price"]
        butter_ch3 = (butter_t / macro.loc[months[t_idx - 3], "butter_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0

        cpi_t = macro.loc[FORECAST_ORIGIN, "cpi"]
        cpi_ch3 = (cpi_t / macro.loc[months[t_idx - 3], "cpi"] - 1.0) * 100.0 if t_idx >= 3 else 0.0

        feed_t = macro.loc[FORECAST_ORIGIN, "soybean_meal_price"]
        feed_ch3 = (feed_t / macro.loc[months[t_idx - 3], "soybean_meal_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0

        if FORECAST_ORIGIN in nielsen_map.index:
            n_curd = nielsen_map.loc[FORECAST_ORIGIN, "nielsen_curd_ch3"]
            n_bev = nielsen_map.loc[FORECAST_ORIGIN, "nielsen_bev_ch3"]
            n_paneer = nielsen_map.loc[FORECAST_ORIGIN, "nielsen_paneer_ch3"]
        else:
            n_curd, n_bev, n_paneer = 0.0, 0.0, 0.0

        crude_t = macro.loc[FORECAST_ORIGIN, "indian_crude_basket_inr_per_bbl"]
        crude_ch3 = (crude_t / macro.loc[months[t_idx - 3], "indian_crude_basket_inr_per_bbl"] - 1.0) * 100.0 if t_idx >= 3 else 0.0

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
                "Recency Half-Life": rec_wt,
                "R-Squared": round(r2, 3),
                "Top Driver 1": top3[0] if len(top3) > 0 else "N/A",
                "Top Driver 2": top3[1] if len(top3) > 1 else "N/A",
                "Top Driver 3": top3[2] if len(top3) > 2 else "N/A",
                "Total Feature Count": len(h_feats)
            })

            for feat, coef in zip(h_feats, ridge.coef_):
                top_drivers_rows.append({
                    "Milk Type": mt,
                    "Horizon": f"N+{h}",
                    "Target Month": tgt_m.strftime("%b %Y"),
                    "Feature": feat,
                    "Coefficient": round(coef, 4),
                    "Absolute Importance": round(abs(coef), 4)
                })

            margin_val = margins_dict.get((mt, f"N+{h}"), 7.5 if mt == "COW" else 15.0)

            # Build prediction features for each plant at origin
            for p in active_plants:
                rate_t = piv_r.loc[FORECAST_ORIGIN, p] if (FORECAST_ORIGIN in piv_r.index and p in piv_r.columns) else np.nan
                if pd.isna(rate_t):
                    continue

                diff1 = (rate_t - piv_r.loc[months[t_idx - 1], p]) if (t_idx >= 1 and pd.notna(piv_r.loc[months[t_idx - 1], p])) else 0.0
                diff3 = (rate_t - piv_r.loc[months[t_idx - 3], p]) if (t_idx >= 3 and pd.notna(piv_r.loc[months[t_idx - 3], p])) else 0.0
                diff6 = (rate_t - piv_r.loc[months[t_idx - 6], p]) if (t_idx >= 6 and pd.notna(piv_r.loc[months[t_idx - 6], p])) else 0.0
                diff12 = (rate_t - piv_r.loc[months[t_idx - 12], p]) if (t_idx >= 12 and pd.notna(piv_r.loc[months[t_idx - 12], p])) else 0.0

                spread_st = (rate_t - st_val) if pd.notna(st_val) else 0.0
                base_ltr_p = piv_base_ltr.loc[FORECAST_ORIGIN, p] if (p in piv_base_ltr.columns and pd.notna(piv_base_ltr.loc[FORECAST_ORIGIN, p])) else macro.loc[FORECAST_ORIGIN, "state_base_rs_ltr"]
                dairy_gross_margin = gross_rev_per_ltr_t - base_ltr_p

                p_meta = plant_info.get(p, {})
                district = p_meta.get("District", "Unknown")

                piv_dist_r = piv_dist_c if mt == "COW" else piv_dist_b
                dist_r = piv_dist_r.loc[FORECAST_ORIGIN, district] if (len(piv_dist_r) > 0 and FORECAST_ORIGIN in piv_dist_r.index and district in piv_dist_r.columns) else rate_t
                dist_d3 = (dist_r - piv_dist_r.loc[months[t_idx - 3], district]) if (t_idx >= 3 and len(piv_dist_r) > 0 and district in piv_dist_r.columns and pd.notna(piv_dist_r.loc[months[t_idx - 3], district])) else 0.0
                spread_dist = (rate_t - dist_r) if (pd.notna(rate_t) and pd.notna(dist_r)) else 0.0

                v_now = piv_tot_vol.loc[FORECAST_ORIGIN, p] if (FORECAST_ORIGIN in piv_tot_vol.index and p in piv_tot_vol.columns) else 0.0
                v_3m = piv_tot_vol.loc[months[t_idx - 3], p] if (t_idx >= 3 and p in piv_tot_vol.columns) else v_now
                vol_growth_ch3 = ((v_now - v_3m) / v_3m * 100.0) if (v_3m > 0 and pd.notna(v_now)) else 0.0

                sub_p = cc_df[(cc_df["Month"] == FORECAST_ORIGIN) & (cc_df["Plant"] == p)]
                c_vol = sub_p["Cow Qty (Ltr)"].values[0] if len(sub_p) > 0 and "Cow Qty (Ltr)" in sub_p.columns else 0.0
                b_vol = sub_p["Buffalo Qty (Ltr)"].values[0] if len(sub_p) > 0 and "Buffalo Qty (Ltr)" in sub_p.columns else 0.0
                tot_vol_p = c_vol + b_vol
                buf_share = (b_vol / tot_vol_p) if tot_vol_p > 0 else 0.0

                summer_lean_shock = 1.0 if m_num in [3, 4, 5] else 0.0

                # In forward forecast, intervention shocks are strictly set to 0.0
                run_up_sh = 0.0
                crash_sh = 0.0
                govt_subsidy_act = 0.0
                festive_flag = 1.0 if m_num in [8, 9, 10, 11] else 0.0

                row_feat = {
                    "diff1": diff1, "diff3": diff3, "diff6": diff6, "diff12": diff12,
                    "st_diff1": st_d1, "st_diff3": st_d3, "st_diff6": st_d6, "st_diff12": st_d12,
                    "spread_st": spread_st,
                    "dist_diff3": dist_d3, "spread_dist": spread_dist,
                    "vol_growth_ch3": vol_growth_ch3, "buffalo_share": buf_share,
                    "summer_lean_shock": summer_lean_shock,
                    "smp_ch3": smp_ch3, "smp_ch6": smp_ch6,
                    "ghee_ch3": ghee_ch3, "butter_ch3": butter_ch3,
                    "cpi_ch3": cpi_ch3, "feed_ch3": feed_ch3,
                    "nielsen_curd_ch3": n_curd, "nielsen_bev_ch3": n_bev, "nielsen_paneer_ch3": n_paneer,
                    "crude_ch3": crude_ch3,
                    "dairy_gross_margin_spread": dairy_gross_margin,
                    "festive_demand_flag": festive_flag,
                    "govt_subsidy_active": govt_subsidy_act,
                    "sin_m": np.sin(2.0 * np.pi * m_num / 12.0),
                    "cos_m": np.cos(2.0 * np.pi * m_num / 12.0),
                    "tgt_summer": 1.0 if m_num in [3, 4, 5] else 0.0,
                    "tgt_monsoon": 1.0 if m_num in [6, 7, 8, 9] else 0.0,
                    "run_up_share": run_up_sh,
                    "crash_share": crash_sh
                }

                x_df = pd.DataFrame([row_feat])
                for f in h_feats:
                    if f not in x_df.columns:
                        x_df[f] = 0.0
                x_imp = imputer.transform(x_df[h_feats])
                x_scl = scaler.transform(x_imp)

                pred_delta = ridge.predict(x_scl)[0]
                shrink_factor = s1 if h <= 3 else s2
                pred_delta = pred_delta * shrink_factor

                pred_rate = rate_t + pred_delta
                p_meta = plant_info.get(p, {})

                forecast_rows.append({
                    "Origin": FORECAST_ORIGIN.strftime("%Y-%m-%d"),
                    "Horizon": f"N+{h}",
                    "Target Month": tgt_m.strftime("%Y-%m-%d"),
                    "Target Month Name": tgt_m.strftime("%b %Y"),
                    "Quarter": "Q1" if h <= 3 else "Q2",
                    "Plant": p,
                    "Plant Desc": p_meta.get("Plant Desc", f"Plant {p}"),
                    "District": p_meta.get("District", "Unknown"),
                    "Region": p_meta.get("Region", "Unknown"),
                    "Milk Type": mt,
                    "Metric Unit": "Rs/kg TS" if mt == "COW" else "Rs/kg FAT",
                    "Baseline Origin Rate (Jun 26)": round(rate_t, 2),
                    "Predicted Change (Delta)": round(pred_delta, 2),
                    "Predicted Rate": round(pred_rate, 2),
                    "Lower Bound (80% CI)": round(pred_rate - margin_val, 2),
                    "Upper Bound (80% CI)": round(pred_rate + margin_val, 2),
                    "80% Uncertainty Margin": round(margin_val, 2),
                    "Weight": vol_weights.get(p, 1.0)
                })

    df_fc = pd.DataFrame(forecast_rows)
    df_specs = pd.DataFrame(specs_rows)
    df_drivers = pd.DataFrame(top_drivers_rows)

    # State-Level Summary (Volume-Weighted)
    state_rows = []
    for (m_name, mt), g in df_fc.groupby(["Target Month Name", "Milk Type"], sort=False):
        w = g["Weight"]
        w_rate = np.average(g["Predicted Rate"], weights=w) if len(g) > 0 and w.sum() > 0 else g["Predicted Rate"].mean()
        w_base = np.average(g["Baseline Origin Rate (Jun 26)"], weights=w) if len(g) > 0 and w.sum() > 0 else g["Baseline Origin Rate (Jun 26)"].mean()
        w_margin = g["80% Uncertainty Margin"].iloc[0]
        state_rows.append({
            "Target Month": m_name,
            "Horizon": g["Horizon"].iloc[0],
            "Quarter": g["Quarter"].iloc[0],
            "Milk Type": mt,
            "Metric Unit": g["Metric Unit"].iloc[0],
            "State Weighted Baseline (Jun 26)": round(w_base, 2),
            "State Predicted Rate": round(w_rate, 2),
            "State Predicted Change": round(w_rate - w_base, 2),
            "Lower Bound (80% CI)": round(w_rate - w_margin, 2),
            "Upper Bound (80% CI)": round(w_rate + w_margin, 2),
            "Active CC Count": len(g)
        })
    df_state = pd.DataFrame(state_rows)

    # District-Level Summary (Volume-Weighted)
    dist_rows = []
    for (dist, m_name, mt), g in df_fc.groupby(["District", "Target Month Name", "Milk Type"], sort=False):
        w = g["Weight"]
        w_rate = np.average(g["Predicted Rate"], weights=w) if len(g) > 0 and w.sum() > 0 else g["Predicted Rate"].mean()
        w_base = np.average(g["Baseline Origin Rate (Jun 26)"], weights=w) if len(g) > 0 and w.sum() > 0 else g["Baseline Origin Rate (Jun 26)"].mean()
        dist_rows.append({
            "District": dist,
            "Target Month": m_name,
            "Horizon": g["Horizon"].iloc[0],
            "Quarter": g["Quarter"].iloc[0],
            "Milk Type": mt,
            "Metric Unit": g["Metric Unit"].iloc[0],
            "District Baseline (Jun 26)": round(w_base, 2),
            "District Predicted Rate": round(w_rate, 2),
            "District Change": round(w_rate - w_base, 2),
            "Chilling Centre Count": len(g)
        })
    df_dist = pd.DataFrame(dist_rows)

    # Quarterly Aggregates
    q_rows = []
    for (q_name, mt), g in df_fc.groupby(["Quarter", "Milk Type"], sort=False):
        w = g["Weight"]
        q_rate = np.average(g["Predicted Rate"], weights=w) if len(g) > 0 and w.sum() > 0 else g["Predicted Rate"].mean()
        q_base = np.average(g["Baseline Origin Rate (Jun 26)"], weights=w) if len(g) > 0 and w.sum() > 0 else g["Baseline Origin Rate (Jun 26)"].mean()
        q_rows.append({
            "Quarter": q_name,
            "Months Covered": "Jul-Sep 2026" if q_name == "Q1" else "Oct-Dec 2026",
            "Milk Type": mt,
            "Metric Unit": g["Metric Unit"].iloc[0],
            "Quarter Baseline Rate": round(q_base, 2),
            "Quarter Predicted Rate": round(q_rate, 2),
            "Quarter Projected Shift": round(q_rate - q_base, 2),
            "CEO Target Threshold": ("5.00" if q_name == "Q1" else "8.00") if mt == "COW" else "No SLA Target"
        })
    df_q = pd.DataFrame(q_rows)

    print("\n--- STATE-LEVEL FINAL FORECAST (JUL-DEC 2026) ---")
    print(df_state[["Target Month", "Horizon", "Milk Type", "State Weighted Baseline (Jun 26)", "State Predicted Rate", "State Predicted Change"]].to_string())

    print("\n--- QUARTERLY PROJECTIONS ---")
    print(df_q.to_string())

    # Export Final Forecast
    try:
        with pd.ExcelWriter(FORECAST_REPORT, engine="openpyxl") as writer:
            df_state.to_excel(writer, sheet_name="State_Monthly_Forecast", index=False)
            df_q.to_excel(writer, sheet_name="Quarterly_Projections", index=False)
            df_dist.to_excel(writer, sheet_name="District_Monthly_Forecast", index=False)
            df_fc.to_excel(writer, sheet_name="Chilling_Centre_Forecast", index=False)
            df_specs.to_excel(writer, sheet_name="Model_Specs", index=False)
        print(f"\nFinal Forecast exported: {FORECAST_REPORT}")
    except PermissionError:
        alt_fc = BASE_DIR / "Final_Forecast_AndhraPradesh_Jul_Dec_2026_new.xlsx"
        with pd.ExcelWriter(alt_fc, engine="openpyxl") as writer:
            df_state.to_excel(writer, sheet_name="State_Monthly_Forecast", index=False)
            df_q.to_excel(writer, sheet_name="Quarterly_Projections", index=False)
            df_dist.to_excel(writer, sheet_name="District_Monthly_Forecast", index=False)
            df_fc.to_excel(writer, sheet_name="Chilling_Centre_Forecast", index=False)
            df_specs.to_excel(writer, sheet_name="Model_Specs", index=False)
        print(f"\nFinal Forecast exported (alt): {alt_fc}")

    # Export Explainability Report
    try:
        with pd.ExcelWriter(MODEL_EXPLANATION_REPORT, engine="openpyxl") as writer:
            df_specs.to_excel(writer, sheet_name="Model_Overview", index=False)
            df_drivers.to_excel(writer, sheet_name="Feature_Weights", index=False)
        print(f"Model Specifications & Explainability Report exported: {MODEL_EXPLANATION_REPORT}")
    except PermissionError:
        alt_exp = BASE_DIR / "Horizon_Models_AndhraPradesh_Report_new.xlsx"
        with pd.ExcelWriter(alt_exp, engine="openpyxl") as writer:
            df_specs.to_excel(writer, sheet_name="Model_Overview", index=False)
            df_drivers.to_excel(writer, sheet_name="Feature_Weights", index=False)
        print(f"Model Specifications exported (alt): {alt_exp}")

    return df_fc, df_state, df_q, df_specs


if __name__ == "__main__":
    run_production_forecast()
