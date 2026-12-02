# ==============================================================================
# STEP 3: FINAL PRODUCTION FORECAST & HORIZON MODELS EXPLAINABILITY (ANDHRA PRADESH DISTRICT)
# ==============================================================================
# 1. Imports from config.py (centralized paths & locked parameters).
# 2. Honest uncertainty intervals: True Empirical 80% Residual Intervals from 2025 backtest.
# 3. Trains the 6 horizon models on all historical data up to origin (June 2026).
# 4. Generates district and state-level monthly and quarterly projections (Jul-Dec 2026).
# 5. Generates the Model Specifications & Explainability Report (standardized weights, R2, top drivers).
# Outputs:
#   - Final_Forecast_AndhraPradesh_District_Jul_Dec_2026.xlsx
#   - Horizon_Models_AndhraPradesh_District_Report.xlsx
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
    CLEAN_TRAIN_FILE, INPUT_DIST_CSV, INPUT_DIST_EXCEL,
    BACKTEST_REPORT, FORECAST_REPORT, MODEL_EXPLANATION_REPORT,
    FORECAST_ORIGIN, FORECAST_MONTHS, MODEL_PARAMS
)


def load_data_and_margins():
    if INPUT_DIST_CSV and INPUT_DIST_CSV.exists():
        dist_df = pd.read_csv(INPUT_DIST_CSV)
    else:
        dist_df = pd.read_excel(INPUT_DIST_EXCEL)

    dist_df["Month"] = pd.to_datetime(dist_df["Month"])
    months = sorted(dist_df["Month"].unique())

    vol_c_col = "Cow_TS_Kgs" if "Cow_TS_Kgs" in dist_df.columns else "TS Kgs"
    vol_b_col = "Buf_FAT_Kgs" if "Buf_FAT_Kgs" in dist_df.columns else "FAT Kgs"

    piv_cow_r = dist_df.pivot(index="Month", columns="District", values="Rate_Cow")
    piv_buf_r = dist_df.pivot(index="Month", columns="District", values="Rate_Buf")
    piv_cow_v = dist_df.pivot(index="Month", columns="District", values=vol_c_col)
    piv_buf_v = dist_df.pivot(index="Month", columns="District", values=vol_b_col)
    piv_tot_v = dist_df.pivot(index="Month", columns="District", values="Total Qty (Ltr)")
    piv_mccs = dist_df.pivot(index="Month", columns="District", values="Active MCCs")
    piv_base_ltr = dist_df.pivot(index="Month", columns="District", values="Base Rs/Ltr (wtd)")

    ema6_cow = piv_cow_r.ffill(limit=2).ewm(span=6, adjust=False).mean()
    ema6_buf = piv_buf_r.ffill(limit=2).ewm(span=6, adjust=False).mean()

    reg_cow_dict, reg_buf_dict = {}, {}
    for (m, reg_name), g in dist_df.groupby(["Month", "Region"]):
        sc = g[g["Rate_Cow"].notna() & (g[vol_c_col] > 0)]
        if len(sc) > 0:
            reg_cow_dict[(m, reg_name)] = (sc["Rate_Cow"] * sc[vol_c_col]).sum() / sc[vol_c_col].sum()
        sb = g[g["Rate_Buf"].notna() & (g[vol_b_col] > 0)]
        if len(sb) > 0:
            reg_buf_dict[(m, reg_name)] = (sb["Rate_Buf"] * sb[vol_b_col]).sum() / sb[vol_b_col].sum()
    piv_reg_cow = pd.Series(reg_cow_dict).unstack() if reg_cow_dict else pd.DataFrame()
    piv_reg_buf = pd.Series(reg_buf_dict).unstack() if reg_buf_dict else pd.DataFrame()

    macro = dist_df.groupby("Month").agg({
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
        sc = dist_df[(dist_df["Month"] == t) & dist_df["Rate_Cow"].notna() & (dist_df[vol_c_col] > 0)]
        st_cow_dict[t] = (sc["Rate_Cow"] * sc[vol_c_col]).sum() / sc[vol_c_col].sum() if len(sc) > 0 else np.nan

        sb = dist_df[(dist_df["Month"] == t) & dist_df["Rate_Buf"].notna() & (dist_df[vol_b_col] > 0)]
        st_buf_dict[t] = (sb["Rate_Buf"] * sb[vol_b_col]).sum() / sb[vol_b_col].sum() if len(sb) > 0 else np.nan

    s_cow = pd.Series(st_cow_dict).sort_index()
    s_buf = pd.Series(st_buf_dict).sort_index()

    nielsen_file = Path(r"C:\Data_internal_external\AndhraPradesh_chilling_centre_data\nielsen_features_extended.csv")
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

    return dist_df, macro, piv_cow_r, piv_buf_r, piv_cow_v, piv_buf_v, piv_tot_v, piv_mccs, piv_base_ltr, ema6_cow, ema6_buf, piv_reg_cow, piv_reg_buf, tdf, s_cow, s_buf, nielsen_map, margins_dict


def run_production_forecast():
    print("====================================================================")
    print("RUNNING FINAL ANDHRA PRADESH DISTRICT PRODUCTION FORECAST (JUL-DEC 2026)")
    print(f"Origin Month: {FORECAST_ORIGIN.strftime('%Y-%m-%d')} | Target Range: Jul 2026 to Dec 2026")
    print("Scope: 17 Administrative Districts across 5 Agro-Economic Regions")
    print("====================================================================")

    dist_df, macro, piv_cow_r, piv_buf_r, piv_cow_v, piv_buf_v, piv_tot_v, piv_mccs, piv_base_ltr, ema6_cow, ema6_buf, piv_reg_cow, piv_reg_buf, tdf, s_cow, s_buf, nielsen_map, margins_dict = load_data_and_margins()

    months = sorted(dist_df["Month"].unique())
    t_idx = months.index(FORECAST_ORIGIN)

    # District regional metadata mapping
    dist_reg_map = {}
    for d, g in dist_df.groupby("District"):
        top_reg = g["Region"].dropna().value_counts().index[0] if g["Region"].notna().any() else "Unknown"
        dist_reg_map[d] = top_reg

    forecast_rows = []
    specs_rows = []
    top_drivers_rows = []

    for mt in ["COW", "BUFFALO"]:
        cfg = MODEL_PARAMS[mt]
        alpha_val = cfg["alpha"]
        alpha_q2 = cfg.get("alpha_q2", alpha_val)
        rec_wt = cfg["recency"]
        horizon_feats_map = cfg["horizon_feats"]
        s1 = cfg["shrink_q1"]
        s2 = cfg["shrink_q2"]

        piv_r = piv_cow_r if mt == "COW" else piv_buf_r
        piv_v = piv_cow_v if mt == "COW" else piv_buf_v
        st_series = s_cow if mt == "COW" else s_buf

        mt_tdf = tdf[tdf["milk_type"] == mt].copy()

        # Active districts for this species at origin
        active_districts = [d for d in piv_r.columns if piv_r.loc[:FORECAST_ORIGIN, d].iloc[-3:].notna().any()]
        vol_weights = piv_v.loc[FORECAST_ORIGIN, active_districts].fillna(1.0).to_dict() if FORECAST_ORIGIN in piv_v.index else {d: 1.0 for d in active_districts}

        st_val = st_series.loc[FORECAST_ORIGIN]
        st_d1 = (st_val - st_series.iloc[t_idx - 1]) if t_idx >= 1 else 0.0
        st_d2 = (st_val - st_series.iloc[t_idx - 2]) if t_idx >= 2 else 0.0
        st_d3 = (st_val - st_series.iloc[t_idx - 3]) if t_idx >= 3 else 0.0
        st_d6 = (st_val - st_series.iloc[t_idx - 6]) if t_idx >= 6 else 0.0
        st_d12 = (st_val - st_series.iloc[t_idx - 12]) if t_idx >= 12 else 0.0

        smp_t = macro.loc[FORECAST_ORIGIN, "smp_price"]
        smp_ch1 = (smp_t / macro.loc[months[t_idx - 1], "smp_price"] - 1.0) * 100.0 if t_idx >= 1 else 0.0
        smp_ch3 = (smp_t / macro.loc[months[t_idx - 3], "smp_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
        smp_ch6 = (smp_t / macro.loc[months[t_idx - 6], "smp_price"] - 1.0) * 100.0 if t_idx >= 6 else 0.0

        ghee_t = macro.loc[FORECAST_ORIGIN, "ghee_price"]
        ghee_ch1 = (ghee_t / macro.loc[months[t_idx - 1], "ghee_price"] - 1.0) * 100.0 if t_idx >= 1 else 0.0
        ghee_ch3 = (ghee_t / macro.loc[months[t_idx - 3], "ghee_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0

        butter_t = macro.loc[FORECAST_ORIGIN, "butter_price"]
        butter_ch1 = (butter_t / macro.loc[months[t_idx - 1], "butter_price"] - 1.0) * 100.0 if t_idx >= 1 else 0.0
        butter_ch3 = (butter_t / macro.loc[months[t_idx - 3], "butter_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0

        cpi_t = macro.loc[FORECAST_ORIGIN, "cpi"]
        cpi_ch1 = (cpi_t / macro.loc[months[t_idx - 1], "cpi"] - 1.0) * 100.0 if t_idx >= 1 else 0.0
        cpi_ch3 = (cpi_t / macro.loc[months[t_idx - 3], "cpi"] - 1.0) * 100.0 if t_idx >= 3 else 0.0

        feed_t = macro.loc[FORECAST_ORIGIN, "soybean_meal_price"]
        feed_ch1 = (feed_t / macro.loc[months[t_idx - 1], "soybean_meal_price"] - 1.0) * 100.0 if t_idx >= 1 else 0.0
        feed_ch3 = (feed_t / macro.loc[months[t_idx - 3], "soybean_meal_price"] - 1.0) * 100.0 if t_idx >= 3 else 0.0

        if FORECAST_ORIGIN in nielsen_map.index:
            n_curd_1 = nielsen_map.loc[FORECAST_ORIGIN, "nielsen_curd_ch1"] if "nielsen_curd_ch1" in nielsen_map.columns else 0.0
            n_curd = nielsen_map.loc[FORECAST_ORIGIN, "nielsen_curd_ch3"]
            n_bev = nielsen_map.loc[FORECAST_ORIGIN, "nielsen_bev_ch3"]
            n_paneer = nielsen_map.loc[FORECAST_ORIGIN, "nielsen_paneer_ch3"]
        else:
            n_curd_1, n_curd, n_bev, n_paneer = 0.0, 0.0, 0.0, 0.0

        crude_t = macro.loc[FORECAST_ORIGIN, "indian_crude_basket_inr_per_bbl"]
        crude_ch1 = (crude_t / macro.loc[months[t_idx - 1], "indian_crude_basket_inr_per_bbl"] - 1.0) * 100.0 if t_idx >= 1 else 0.0
        crude_ch3 = (crude_t / macro.loc[months[t_idx - 3], "indian_crude_basket_inr_per_bbl"] - 1.0) * 100.0 if t_idx >= 3 else 0.0
        gross_rev_per_ltr_t = (0.085 * smp_t) + (0.045 * butter_t)

        for h in range(1, 7):
            tgt_m = FORECAST_MONTHS[h - 1]
            m_num = tgt_m.month
            h_feats = [f for f in horizon_feats_map[h] if f in mt_tdf.columns]

            train = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["target_month"] <= FORECAST_ORIGIN) & mt_tdf["target"].notna()].copy()
            if len(train) < 5:
                continue

            if rec_wt is not None:
                age = (FORECAST_ORIGIN - train["target_month"]).dt.days / 30.4
                sample_weight = np.exp(-np.log(2.0) * age / rec_wt)
            else:
                sample_weight = np.ones(len(train))

            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            scaler = StandardScaler()
            X_imp = imputer.fit_transform(train[h_feats])
            X_scl = scaler.fit_transform(X_imp)

            h_alpha = alpha_val if h <= 3 else alpha_q2
            ridge = Ridge(alpha=h_alpha)
            ridge.fit(X_scl, train["target"], sample_weight=sample_weight)

            # Explainability
            r2 = ridge.score(X_scl, train["target"], sample_weight=sample_weight)
            coefs = pd.Series(ridge.coef_, index=h_feats).abs().sort_values(ascending=False)
            top3 = coefs.head(3).index.tolist()

            specs_rows.append({
                "Milk Type": mt,
                "Horizon": f"N+{h}",
                "Target Month": tgt_m.strftime("%b %Y"),
                "Alpha": h_alpha,
                "Recency Half-Life": rec_wt if rec_wt else "None (Equal)",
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

            margin_val = margins_dict.get((mt, h), 7.5 if mt == "COW" else 15.0)

            # Build prediction features for each district at origin
            for d in active_districts:
                rate_t = piv_r.loc[FORECAST_ORIGIN, d] if (FORECAST_ORIGIN in piv_r.index and d in piv_r.columns) else np.nan
                if pd.isna(rate_t):
                    continue

                diff1 = (rate_t - piv_r.loc[months[t_idx - 1], d]) if (t_idx >= 1 and pd.notna(piv_r.loc[months[t_idx - 1], d])) else 0.0
                diff2 = (rate_t - piv_r.loc[months[t_idx - 2], d]) if (t_idx >= 2 and pd.notna(piv_r.loc[months[t_idx - 2], d])) else 0.0
                diff3 = (rate_t - piv_r.loc[months[t_idx - 3], d]) if (t_idx >= 3 and pd.notna(piv_r.loc[months[t_idx - 3], d])) else 0.0
                diff6 = (rate_t - piv_r.loc[months[t_idx - 6], d]) if (t_idx >= 6 and pd.notna(piv_r.loc[months[t_idx - 6], d])) else 0.0
                diff12 = (rate_t - piv_r.loc[months[t_idx - 12], d]) if (t_idx >= 12 and pd.notna(piv_r.loc[months[t_idx - 12], d])) else 0.0

                d2 = (piv_r.loc[months[t_idx - 1], d] - piv_r.loc[months[t_idx - 2], d]) if (t_idx >= 2 and d in piv_r.columns and pd.notna(piv_r.loc[months[t_idx - 1], d]) and pd.notna(piv_r.loc[months[t_idx - 2], d])) else diff1
                price_accel = (diff1 - d2) if (pd.notna(diff1) and pd.notna(d2)) else 0.0

                if t_idx >= 2 and pd.notna(piv_r.loc[months[t_idx - 1], d]) and pd.notna(piv_r.loc[months[t_idx - 2], d]):
                    volatility_3m = float(np.std([piv_r.loc[months[t_idx - 2], d], piv_r.loc[months[t_idx - 1], d], rate_t]))
                else:
                    volatility_3m = 0.0

                spread_st = (rate_t - st_val) if pd.notna(st_val) else 0.0
                if t_idx >= 1:
                    prev_st_val = s_cow.iloc[t_idx - 1] if mt == "COW" else s_buf.iloc[t_idx - 1]
                    prev_rate_d = piv_r.loc[months[t_idx - 1], d] if d in piv_r.columns else np.nan
                    spread_st_prev = (prev_rate_d - prev_st_val) if (pd.notna(prev_rate_d) and pd.notna(prev_st_val)) else spread_st
                    spread_st_diff1 = spread_st - spread_st_prev
                else:
                    spread_st_diff1 = 0.0

                base_ltr_d = piv_base_ltr.loc[FORECAST_ORIGIN, d] if (d in piv_base_ltr.columns and pd.notna(piv_base_ltr.loc[FORECAST_ORIGIN, d])) else macro.loc[FORECAST_ORIGIN, "state_base_rs_ltr"]
                dairy_gross_margin = gross_rev_per_ltr_t - base_ltr_d

                v_now = piv_tot_v.loc[FORECAST_ORIGIN, d] if (FORECAST_ORIGIN in piv_tot_v.index and d in piv_tot_v.columns) else 0.0
                v_1m = piv_tot_v.loc[months[t_idx - 1], d] if (t_idx >= 1 and d in piv_tot_v.columns) else v_now
                v_3m = piv_tot_v.loc[months[t_idx - 3], d] if (t_idx >= 3 and d in piv_tot_v.columns) else v_now
                vol_ch1 = ((v_now - v_1m) / v_1m * 100.0) if (v_1m > 0 and pd.notna(v_now)) else 0.0
                vol_growth_ch3 = ((v_now - v_3m) / v_3m * 100.0) if (v_3m > 0 and pd.notna(v_now)) else 0.0

                sub_d = dist_df[(dist_df["Month"] == FORECAST_ORIGIN) & (dist_df["District"] == d)]
                c_vol = sub_d["Cow Qty (Ltr)"].values[0] if len(sub_d) > 0 and "Cow Qty (Ltr)" in sub_d.columns else 0.0
                b_vol = sub_d["Buffalo Qty (Ltr)"].values[0] if len(sub_d) > 0 and "Buffalo Qty (Ltr)" in sub_d.columns else 0.0
                tot_vol_d = c_vol + b_vol
                buf_share = (b_vol / tot_vol_d) if tot_vol_d > 0 else 0.0
                cow_share = (c_vol / tot_vol_d) if tot_vol_d > 0 else 0.0

                thi_val = sub_d["thi"].values[0] if len(sub_d) > 0 and "thi" in sub_d.columns and pd.notna(sub_d["thi"].values[0]) else 70.0
                thi_stress = max(0.0, thi_val - 72.0)
                if t_idx >= 1:
                    prev_sub_d = dist_df[(dist_df["Month"] == months[t_idx - 1]) & (dist_df["District"] == d)]
                    prev_thi = prev_sub_d["thi"].values[0] if (len(prev_sub_d) > 0 and pd.notna(prev_sub_d["thi"].values[0])) else thi_val
                    thi_ch1 = thi_val - prev_thi
                else:
                    thi_ch1 = 0.0
                summer_lean_shock = 1.0 if m_num in [3, 4, 5] else 0.0

                rate_c_d = piv_cow_r.loc[FORECAST_ORIGIN, d] if (FORECAST_ORIGIN in piv_cow_r.index and d in piv_cow_r.columns) else np.nan
                rate_b_d = piv_buf_r.loc[FORECAST_ORIGIN, d] if (FORECAST_ORIGIN in piv_buf_r.index and d in piv_buf_r.columns) else np.nan
                cross_ratio = (rate_b_d / rate_c_d) if (pd.notna(rate_b_d) and pd.notna(rate_c_d) and rate_c_d > 0) else 2.70

                reg_d = dist_reg_map.get(d, "Unknown")
                ly_t = FORECAST_ORIGIN - pd.DateOffset(years=1)
                ly_tgt = ly_t + pd.DateOffset(months=h)
                ly_h_delta = (piv_r.loc[ly_tgt, d] - piv_r.loc[ly_t, d]) if (ly_t in piv_r.index and ly_tgt in piv_r.index and d in piv_r.columns and pd.notna(piv_r.loc[ly_tgt, d]) and pd.notna(piv_r.loc[ly_t, d])) else np.nan
                ly_tgt_prev = ly_tgt - pd.DateOffset(months=1)
                ly_m1_delta = (piv_r.loc[ly_tgt, d] - piv_r.loc[ly_tgt_prev, d]) if (ly_tgt in piv_r.index and ly_tgt_prev in piv_r.index and d in piv_r.columns and pd.notna(piv_r.loc[ly_tgt, d]) and pd.notna(piv_r.loc[ly_tgt_prev, d])) else np.nan

                ema6_piv = ema6_cow if mt == "COW" else ema6_buf
                ema6_val = ema6_piv.loc[FORECAST_ORIGIN, d] if (FORECAST_ORIGIN in ema6_piv.index and d in ema6_piv.columns) else rate_t
                ema6_gap = (rate_t - ema6_val) if pd.notna(ema6_val) else 0.0

                piv_reg = piv_reg_cow if mt == "COW" else piv_reg_buf
                reg_t_val = piv_reg.loc[FORECAST_ORIGIN, reg_d] if (FORECAST_ORIGIN in piv_reg.index and reg_d in piv_reg.columns) else np.nan
                reg_1_val = piv_reg.loc[months[t_idx - 1], reg_d] if (t_idx >= 1 and reg_d in piv_reg.columns) else np.nan
                reg_3_val = piv_reg.loc[months[t_idx - 3], reg_d] if (t_idx >= 3 and reg_d in piv_reg.columns) else np.nan
                reg_diff1 = (reg_t_val - reg_1_val) if (pd.notna(reg_t_val) and pd.notna(reg_1_val)) else 0.0
                reg_diff3 = (reg_t_val - reg_3_val) if (pd.notna(reg_t_val) and pd.notna(reg_3_val)) else 0.0

                mc_t = piv_mccs.loc[FORECAST_ORIGIN, d] if (FORECAST_ORIGIN in piv_mccs.index and d in piv_mccs.columns) else np.nan
                mc_3 = piv_mccs.loc[months[t_idx - 3], d] if (t_idx >= 3 and d in piv_mccs.columns) else np.nan
                mcc_ch3 = ((mc_t - mc_3) / mc_3 * 100.0) if (pd.notna(mc_t) and pd.notna(mc_3) and mc_3 > 0) else 0.0

                row_feat = {
                    "diff1": diff1, "diff2": diff2, "diff3": diff3, "diff6": diff6, "diff12": diff12,
                    "st_diff1": st_d1, "st_diff2": st_d2, "st_diff3": st_d3, "st_diff6": st_d6, "st_diff12": st_d12,
                    "spread_st": spread_st, "spread_st_diff1": spread_st_diff1,
                    "price_accel": price_accel,
                    "volatility_3m": volatility_3m,
                    "ema6_gap": ema6_gap,
                    "ly_h_delta": ly_h_delta, "ly_m1_delta": ly_m1_delta,
                    "reg_diff1": reg_diff1, "reg_diff3": reg_diff3,
                    "mcc_ch3": mcc_ch3,
                    "vol_ch1": vol_ch1, "vol_growth_ch3": vol_growth_ch3,
                    "buffalo_share": buf_share, "cow_share": cow_share,
                    "thi_stress": thi_stress, "thi_ch1": thi_ch1, "summer_lean_shock": summer_lean_shock,
                    "cross_ratio": cross_ratio,
                    "smp_ch1": smp_ch1, "smp_ch3": smp_ch3, "smp_ch6": smp_ch6,
                    "ghee_ch1": ghee_ch1, "ghee_ch3": ghee_ch3,
                    "butter_ch1": butter_ch1, "butter_ch3": butter_ch3,
                    "cpi_ch1": cpi_ch1, "cpi_ch3": cpi_ch3,
                    "feed_ch1": feed_ch1, "feed_ch3": feed_ch3,
                    "nielsen_curd_ch1": n_curd_1, "nielsen_curd_ch3": n_curd,
                    "nielsen_bev_ch3": n_bev, "nielsen_paneer_ch3": n_paneer,
                    "crude_ch1": crude_ch1, "crude_ch3": crude_ch3,
                    "dairy_gross_margin_spread": dairy_gross_margin,
                    "festive_demand_flag": 1.0 if m_num in [8, 9, 10, 11] else 0.0,
                    "govt_subsidy_active": 0.0,
                    "sin_m": np.sin(2.0 * np.pi * m_num / 12.0),
                    "cos_m": np.cos(2.0 * np.pi * m_num / 12.0),
                    "tgt_summer": 1.0 if m_num in [3, 4, 5] else 0.0,
                    "tgt_monsoon": 1.0 if m_num in [6, 7, 8, 9] else 0.0,
                    "run_up_share": 0.0,
                    "crash_share": 0.0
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
                reg = dist_reg_map.get(d, "Unknown")

                forecast_rows.append({
                    "Origin": FORECAST_ORIGIN.strftime("%Y-%m-%d"),
                    "Horizon": f"N+{h}",
                    "Target Month": tgt_m.strftime("%Y-%m-%d"),
                    "Target Month Name": tgt_m.strftime("%b %Y"),
                    "Quarter": "Q1" if h <= 3 else "Q2",
                    "District": d,
                    "Region": reg,
                    "Milk Type": mt,
                    "Metric Unit": "Rs/kg TS" if mt == "COW" else "Rs/kg FAT",
                    "Baseline Origin Rate (Jun 26)": round(rate_t, 2),
                    "Predicted Change (Delta)": round(pred_delta, 2),
                    "Predicted Rate": round(pred_rate, 2),
                    "Lower Bound (80% CI)": round(pred_rate - margin_val, 2),
                    "Upper Bound (80% CI)": round(pred_rate + margin_val, 2),
                    "80% Uncertainty Margin": round(margin_val, 2),
                    "Weight": vol_weights.get(d, 1.0)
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
            "Active District Count": len(g)
        })
    df_state = pd.DataFrame(state_rows)

    # District Quarterly Summary
    dist_q_rows = []
    for (d, q_name, mt), g in df_fc.groupby(["District", "Quarter", "Milk Type"], sort=False):
        q_rate = g["Predicted Rate"].mean()
        q_base = g["Baseline Origin Rate (Jun 26)"].iloc[0]
        reg = g["Region"].iloc[0]
        dist_q_rows.append({
            "District": d,
            "Region": reg,
            "Quarter": q_name,
            "Months Covered": "Jul-Sep 2026" if q_name == "Q1" else "Oct-Dec 2026",
            "Milk Type": mt,
            "Metric Unit": g["Metric Unit"].iloc[0],
            "Baseline Rate (Jun 26)": round(q_base, 2),
            "Predicted Quarterly Rate": round(q_rate, 2),
            "Projected Quarterly Shift": round(q_rate - q_base, 2),
            "Quarterly Weight": round(g["Weight"].mean(), 1)
        })
    df_dist_q = pd.DataFrame(dist_q_rows)

    # State Quarterly Aggregates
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
            "State Baseline Rate (Jun 26)": round(q_base, 2),
            "State Predicted Rate": round(q_rate, 2),
            "State Projected Shift": round(q_rate - q_base, 2),
            "CEO Target Threshold": ("5.00" if q_name == "Q1" else "8.00") if mt == "COW" else "No SLA Target"
        })
    df_q = pd.DataFrame(q_rows)

    print("\n--- STATE-LEVEL FINAL FORECAST (JUL-DEC 2026) ---")
    print(df_state[["Target Month", "Horizon", "Milk Type", "State Weighted Baseline (Jun 26)", "State Predicted Rate", "State Predicted Change"]].to_string())

    print("\n--- STATE QUARTERLY PROJECTIONS ---")
    print(df_q.to_string())

    # Export Final Forecast
    with pd.ExcelWriter(FORECAST_REPORT, engine="openpyxl") as writer:
        df_state.to_excel(writer, sheet_name="State_Monthly_Forecast", index=False)
        df_q.to_excel(writer, sheet_name="State_Quarterly_Forecast", index=False)
        df_fc.to_excel(writer, sheet_name="District_Monthly_Forecast", index=False)
        df_dist_q.to_excel(writer, sheet_name="District_Quarterly_Forecast", index=False)
        df_specs.to_excel(writer, sheet_name="Model_Specs", index=False)
    print(f"\nFinal Forecast exported: {FORECAST_REPORT}")

    # Export Explainability Report
    with pd.ExcelWriter(MODEL_EXPLANATION_REPORT, engine="openpyxl") as writer:
        df_specs.to_excel(writer, sheet_name="Model_Overview", index=False)
        df_drivers.to_excel(writer, sheet_name="Feature_Weights", index=False)
    print(f"Model Specifications & Explainability Report exported: {MODEL_EXPLANATION_REPORT}")

    return df_fc, df_state, df_q, df_specs


if __name__ == "__main__":
    run_production_forecast()
