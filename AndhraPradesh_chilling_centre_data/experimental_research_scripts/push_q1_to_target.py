# ==============================================================================
# PUSH_Q1_TO_TARGET.PY - ADVANCED FEATURE ENGINEERING & TARGET OPTIMIZATION (< 5.0)
# ==============================================================================
# Tests 5 new high-signal features and aggressive pruning of noisy features:
# 1. District Momentum: dist_diff1, dist_diff3 (smooths plant route noise at district level)
# 2. District Basis Spread: spread_dist = rate_plant - rate_district
# 3. Supply Elasticity / Volume Momentum: vol_growth_ch3 (3m % change in procurement volume)
# 4. Price Acceleration: price_accel = diff1 - (diff2 - diff1)
# 5. Cross-Species Ratio: cow_buf_ratio = rate_buf / rate_cow
# 6. Physiological Heat Stress: thi_stress = max(0, thi - 72)
# 7. Summer Lean Shock: summer_lean_shock = 1 if month in [3,4,5] else 0
# 8. Plant Species Share: buffalo_share = buf_vol / tot_vol
# 9. Volume-Regularized Training Sample Weights: w = recency_wt * sqrt(plant_volume)
# ==============================================================================

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, BayesianRidge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import lightgbm as lgb

BASE_DIR = Path(r"C:\Data_internal_external\AndhraPradesh_chilling_centre_data")
sys.path.append(str(BASE_DIR))

from compare_models_ap import load_data, TEST_ORIGINS

cc_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf = load_data()
cc_df["Month"] = pd.to_datetime(cc_df["Month"])
months = sorted(cc_df["Month"].unique())
plants = sorted(cc_df["Plant"].unique())

print("[1/4] Engineering District-Level & Supply Momentum Features...")

# 1. District-level volume-weighted rates
dist_rates_cow = {}
dist_rates_buf = {}
for (m, d), g in cc_df.groupby(["Month", "District"]):
    sub_c = g[g["Rate_Cow"].notna() & (g["TS Kgs"] > 0)]
    if len(sub_c) > 0:
        dist_rates_cow[(m, d)] = (sub_c["Rate_Cow"] * sub_c["TS Kgs"]).sum() / sub_c["TS Kgs"].sum()

    sub_b = g[g["Rate_Buf"].notna() & (g["FAT Kgs"] > 0)]
    if len(sub_b) > 0:
        dist_rates_buf[(m, d)] = (sub_b["Rate_Buf"] * sub_b["FAT Kgs"]).sum() / sub_b["FAT Kgs"].sum()

# District pivots
df_dist_c = pd.DataFrame([{"Month": m, "District": d, "dist_rate_cow": r} for (m, d), r in dist_rates_cow.items()])
piv_dist_c = df_dist_c.pivot(index="Month", columns="District", values="dist_rate_cow") if len(df_dist_c) > 0 else pd.DataFrame()

df_dist_b = pd.DataFrame([{"Month": m, "District": d, "dist_rate_buf": r} for (m, d), r in dist_rates_buf.items()])
piv_dist_b = df_dist_b.pivot(index="Month", columns="District", values="dist_rate_buf") if len(df_dist_b) > 0 else pd.DataFrame()

# Plant metadata map
plant_meta = cc_df[["Plant", "District"]].drop_duplicates().set_index("Plant")["District"].to_dict()

# Volume pivots
piv_tot_vol = cc_df.pivot(index="Month", columns="Plant", values="Total Qty (Ltr)")

# Build rich feature dictionary per (Month, Plant, MilkType)
feature_records = {}

for t_idx, t in enumerate(months):
    m_num = t.month
    for p in plants:
        dist = plant_meta.get(p, "Unknown")

        # --- COW METRICS ---
        rate_c = piv_rate_cow.loc[t, p] if (t in piv_rate_cow.index and p in piv_rate_cow.columns) else np.nan
        rate_b = piv_rate_buf.loc[t, p] if (t in piv_rate_buf.index and p in piv_rate_buf.columns) else np.nan

        # District rate
        dist_r_c = piv_dist_c.loc[t, dist] if (t in piv_dist_c.index and dist in piv_dist_c.columns) else rate_c
        dist_d1_c = (dist_r_c - piv_dist_c.loc[months[t_idx - 1], dist]) if (t_idx >= 1 and dist in piv_dist_c.columns and pd.notna(piv_dist_c.loc[months[t_idx - 1], dist])) else 0.0
        dist_d3_c = (dist_r_c - piv_dist_c.loc[months[t_idx - 3], dist]) if (t_idx >= 3 and dist in piv_dist_c.columns and pd.notna(piv_dist_c.loc[months[t_idx - 3], dist])) else 0.0

        dist_r_b = piv_dist_b.loc[t, dist] if (t in piv_dist_b.index and dist in piv_dist_b.columns) else rate_b
        dist_d1_b = (dist_r_b - piv_dist_b.loc[months[t_idx - 1], dist]) if (t_idx >= 1 and dist in piv_dist_b.columns and pd.notna(piv_dist_b.loc[months[t_idx - 1], dist])) else 0.0
        dist_d3_b = (dist_r_b - piv_dist_b.loc[months[t_idx - 3], dist]) if (t_idx >= 3 and dist in piv_dist_b.columns and pd.notna(piv_dist_b.loc[months[t_idx - 3], dist])) else 0.0

        # Plant rate momentum
        d1_c = (rate_c - piv_rate_cow.loc[months[t_idx - 1], p]) if (t_idx >= 1 and pd.notna(piv_rate_cow.loc[months[t_idx - 1], p])) else 0.0
        d2_c = (piv_rate_cow.loc[months[t_idx - 1], p] - piv_rate_cow.loc[months[t_idx - 2], p]) if (t_idx >= 2 and pd.notna(piv_rate_cow.loc[months[t_idx - 1], p]) and pd.notna(piv_rate_cow.loc[months[t_idx - 2], p])) else d1_c
        accel_c = d1_c - d2_c

        d1_b = (rate_b - piv_rate_buf.loc[months[t_idx - 1], p]) if (t_idx >= 1 and pd.notna(piv_rate_buf.loc[months[t_idx - 1], p])) else 0.0
        d2_b = (piv_rate_buf.loc[months[t_idx - 1], p] - piv_rate_buf.loc[months[t_idx - 2], p]) if (t_idx >= 2 and pd.notna(piv_rate_buf.loc[months[t_idx - 1], p]) and pd.notna(piv_rate_buf.loc[months[t_idx - 2], p])) else d1_b
        accel_b = d1_b - d2_b

        # Spreads
        spread_dist_c = (rate_c - dist_r_c) if (pd.notna(rate_c) and pd.notna(dist_r_c)) else 0.0
        spread_dist_b = (rate_b - dist_r_b) if (pd.notna(rate_b) and pd.notna(dist_r_b)) else 0.0

        # Cross-species ratio
        cross_ratio = (rate_b / rate_c) if (pd.notna(rate_b) and pd.notna(rate_c) and rate_c > 0) else 2.70

        # Volume growth
        v_now = piv_tot_vol.loc[t, p] if (t in piv_tot_vol.index and p in piv_tot_vol.columns) else 0.0
        v_3m = piv_tot_vol.loc[months[t_idx - 3], p] if (t_idx >= 3 and p in piv_tot_vol.columns) else v_now
        vol_growth = ((v_now - v_3m) / v_3m * 100.0) if (v_3m > 0 and pd.notna(v_now)) else 0.0

        # Physical shocks
        c_sub = cc_df[(cc_df["Month"] == t) & (cc_df["Plant"] == p)]
        thi_val = c_sub["thi"].values[0] if len(c_sub) > 0 else 70.0
        thi_stress = max(0.0, thi_val - 72.0)
        summer_shock = 1.0 if m_num in [3, 4, 5] else 0.0

        c_vol = c_sub["Cow Qty (Ltr)"].values[0] if len(c_sub) > 0 else 0.0
        b_vol = c_sub["Buffalo Qty (Ltr)"].values[0] if len(c_sub) > 0 else 0.0
        tot_vol_p = c_vol + b_vol
        buf_share = (b_vol / tot_vol_p) if tot_vol_p > 0 else 0.0
        cow_share = (c_vol / tot_vol_p) if tot_vol_p > 0 else 0.0

        feature_records[(t, p, "COW")] = {
            "dist_diff1": dist_d1_c,
            "dist_diff3": dist_d3_c,
            "spread_dist": spread_dist_c,
            "price_accel": accel_c,
            "cross_ratio": cross_ratio,
            "vol_growth_ch3": vol_growth,
            "thi_stress": thi_stress,
            "summer_lean_shock": summer_shock,
            "buffalo_share": buf_share,
            "cow_share": cow_share,
            "species_vol": c_vol
        }

        feature_records[(t, p, "BUFFALO")] = {
            "dist_diff1": dist_d1_b,
            "dist_diff3": dist_d3_b,
            "spread_dist": spread_dist_b,
            "price_accel": accel_b,
            "cross_ratio": cross_ratio,
            "vol_growth_ch3": vol_growth,
            "thi_stress": thi_stress,
            "summer_lean_shock": summer_shock,
            "buffalo_share": buf_share,
            "cow_share": cow_share,
            "species_vol": b_vol
        }

# Attach new features to training table
tdf["Month_dt"] = pd.to_datetime(tdf["origin"])
for col in ["dist_diff1", "dist_diff3", "spread_dist", "price_accel", "cross_ratio", "vol_growth_ch3", "thi_stress", "summer_lean_shock", "buffalo_share", "cow_share", "species_vol"]:
    tdf[col] = [feature_records.get((r["Month_dt"], r["plant"], r["milk_type"]), {}).get(col, 0.0) for _, r in tdf.iterrows()]

print(f"[2/4] Enriched training table with 11 advanced features (Total columns: {len(tdf.columns)}).")


def run_q1_pipeline(mt: str, feature_set: list, use_vol_weighting: bool = True, alpha: float = 100.0, shrink: float = 1.0, model_type: str = "ridge"):
    piv_r = piv_rate_cow if mt == "COW" else piv_rate_buf
    piv_v = piv_vol_cow if mt == "COW" else piv_vol_buf
    mt_tdf = tdf[tdf["milk_type"] == mt].copy()
    rec_wt = 24.0 if mt == "COW" else 12.0

    batch_q1 = []
    batch_n1 = []
    batch_n2 = []
    batch_n3 = []
    naive_q1 = []

    for o in TEST_ORIGINS:
        plants_in_origin = mt_tdf[mt_tdf["origin"] == o]["plant"].unique()
        active = [p for p in piv_r.columns if p in plants_in_origin and piv_r.loc[:o, p].iloc[-3:].notna().any()]
        if len(active) == 0:
            continue
        wts_dict = piv_v.loc[o, active].fillna(1.0).to_dict()

        preds_by_h = {}
        for h in [1, 2, 3]:
            h_feats = [f for f in feature_set if f in mt_tdf.columns]
            train = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["target_month"] <= o) & mt_tdf["target"].notna()].copy()
            test = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["origin"] == o) & mt_tdf["plant"].isin(active)].copy()

            if len(train) < 5 or len(test) == 0:
                continue

            # Recency weight
            age = (o - train["target_month"]).dt.days / 30.4
            sample_weight = np.exp(-np.log(2.0) * age / rec_wt)

            # Volume-regularized weighting: prevents 2,000L trace plant from dominating
            if use_vol_weighting:
                vol_penalty = np.sqrt(np.maximum(100.0, train["species_vol"].fillna(100.0)))
                # Normalize so mean is 1.0
                vol_penalty = vol_penalty / vol_penalty.mean()
                sample_weight = sample_weight * vol_penalty

            imp = SimpleImputer(strategy="median", keep_empty_features=True)
            X_tr = imp.fit_transform(train[h_feats])
            X_te = imp.transform(test[h_feats])

            scl = StandardScaler()
            X_tr_scl = scl.fit_transform(X_tr)
            X_te_scl = scl.transform(X_te)

            if model_type == "ridge":
                model = Ridge(alpha=alpha).fit(X_tr_scl, train["target"], sample_weight=sample_weight)
                pred_delta = model.predict(X_te_scl) * shrink
            elif model_type == "bayesian":
                model = BayesianRidge(max_iter=500).fit(X_tr_scl, train["target"])
                pred_delta = model.predict(X_te_scl) * shrink
            elif model_type == "lgb":
                model = lgb.LGBMRegressor(max_depth=3, num_leaves=7, learning_rate=0.03, n_estimators=50,
                                          subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                                          random_state=42, verbose=-1).fit(X_tr, train["target"], sample_weight=sample_weight)
                pred_delta = model.predict(X_te) * shrink

            test["pred_rate"] = test["rate_t"] + pred_delta
            test["actual_rate"] = test["rate_t"] + test["target"]
            test["naive_rate"] = test["rate_t"]
            preds_by_h[h] = test.set_index("plant")

            v_t = test.dropna(subset=["actual_rate", "pred_rate"])
            if len(v_t) > 0:
                w = [wts_dict.get(p, 1.0) for p in v_t["plant"]]
                err = np.average(np.abs(v_t["pred_rate"] - v_t["actual_rate"]), weights=w)
                if h == 1:
                    batch_n1.append(err)
                elif h == 2:
                    batch_n2.append(err)
                elif h == 3:
                    batch_n3.append(err)

        q_act, q_pred, q_naive, q_wts = [], [], [], []
        for p in active:
            p_acts = [preds_by_h[h].loc[p, "actual_rate"] for h in [1, 2, 3] if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "actual_rate"])]
            p_preds = [preds_by_h[h].loc[p, "pred_rate"] for h in [1, 2, 3] if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "pred_rate"])]
            p_naives = [preds_by_h[h].loc[p, "naive_rate"] for h in [1, 2, 3] if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "naive_rate"])]
            if len(p_acts) == 3 and len(p_preds) == 3:
                q_act.append(np.mean(p_acts))
                q_pred.append(np.mean(p_preds))
                q_naive.append(np.mean(p_naives))
                q_wts.append(wts_dict.get(p, 1.0))
        if len(q_act) > 0:
            batch_q1.append(np.average(np.abs(np.array(q_pred) - np.array(q_act)), weights=q_wts))
            naive_q1.append(np.average(np.abs(np.array(q_naive) - np.array(q_act)), weights=q_wts))

    m_q1 = np.mean(batch_q1) if batch_q1 else np.nan
    nv_q1 = np.mean(naive_q1) if naive_q1 else np.nan
    gain = ((nv_q1 - m_q1) / nv_q1 * 100.0) if pd.notna(nv_q1) and nv_q1 > 0 else 0.0

    return {
        "N+1 MAE": round(np.mean(batch_n1), 2) if batch_n1 else np.nan,
        "N+2 MAE": round(np.mean(batch_n2), 2) if batch_n2 else np.nan,
        "N+3 MAE": round(np.mean(batch_n3), 2) if batch_n3 else np.nan,
        "Q1 MAE": round(m_q1, 2),
        "Naive Q1": round(nv_q1, 2),
        "Gain vs Naive (%)": round(gain, 1),
        "Meets Target (<=5.0)": "YES" if m_q1 <= 5.0 else f"+{round(m_q1 - 5.0, 2)}"
    }


print("\n[3/4] Evaluating Feature Combinations for COW Q1...")

# Set 1: Full Baseline
f_cow_base = ["diff1", "diff3", "diff6", "diff12", "st_diff1", "st_diff3", "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "cpi_ch3", "crude_ch3", "dairy_gross_margin_spread", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"]

# Set 2: Pruned Core + Physical (No 12m lag, No CPI, No Crude)
f_cow_physical = ["diff1", "diff3", "st_diff1", "st_diff3", "spread_st", "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "dairy_gross_margin_spread", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon", "thi_stress", "summer_lean_shock", "buffalo_share"]

# Set 3: High-Signal Advanced (Adding District Momentum & Price Acceleration)
f_cow_advanced = [
    "diff1", "diff3", "price_accel",
    "dist_diff1", "dist_diff3", "spread_dist",
    "st_diff1", "st_diff3", "spread_st",
    "vol_growth_ch3", "cross_ratio",
    "feed_ch3", "nielsen_curd_ch3", "smp_ch3",
    "dairy_gross_margin_spread",
    "sin_m", "cos_m", "tgt_summer", "tgt_monsoon",
    "thi_stress", "summer_lean_shock", "buffalo_share"
]

# Set 4: Pure Momentum + District + Summer Shock (Aggressive Pruning: Only 10 core drivers!)
f_cow_ultra_pruned = [
    "diff1", "diff3", "price_accel",
    "dist_diff1", "dist_diff3", "spread_dist",
    "feed_ch3", "nielsen_curd_ch3",
    "summer_lean_shock", "thi_stress", "buffalo_share"
]

experiments_cow = [
    ("Baseline Ridge (Alpha=100, Unweighted)", f_cow_base, False, 100.0, 1.0, "ridge"),
    ("Pruned Physical Ridge (Alpha=100, Unweighted)", f_cow_physical, False, 100.0, 1.0, "ridge"),
    ("Advanced Feature Ridge (Alpha=100, Unweighted)", f_cow_advanced, False, 100.0, 1.0, "ridge"),
    ("Advanced Feature Ridge (Alpha=100, Vol-Weighted)", f_cow_advanced, True, 100.0, 1.0, "ridge"),
    ("Advanced Feature Ridge (Alpha=200, Vol-Weighted)", f_cow_advanced, True, 200.0, 1.0, "ridge"),
    ("Ultra-Pruned 10-Feature Ridge (Alpha=100, Vol-Weighted)", f_cow_ultra_pruned, True, 100.0, 1.0, "ridge"),
    ("Ultra-Pruned 10-Feature Ridge (Alpha=200, Vol-Weighted)", f_cow_ultra_pruned, True, 200.0, 1.0, "ridge"),
    ("Advanced LightGBM (Vol-Weighted)", f_cow_advanced, True, 100.0, 1.0, "lgb"),
    ("Ultra-Pruned LightGBM (Vol-Weighted)", f_cow_ultra_pruned, True, 100.0, 1.0, "lgb")
]

res_cow = []
for name, f_set, v_wt, a_val, sh, m_type in experiments_cow:
    res = run_q1_pipeline("COW", f_set, use_vol_weighting=v_wt, alpha=a_val, shrink=sh, model_type=m_type)
    res["Experiment"] = name
    res_cow.append(res)
    print(f"  {name:50s} -> N+1={res['N+1 MAE']}, Q1={res['Q1 MAE']} (Gain={res['Gain vs Naive (%)']}%)")

df_cow_res = pd.DataFrame(res_cow).sort_values("Q1 MAE")

print("\n[4/4] Evaluating Feature Combinations for BUFFALO Q1...")
f_buf_advanced = [
    "diff1", "diff3", "price_accel",
    "dist_diff1", "dist_diff3", "spread_dist",
    "st_diff1", "st_diff3", "spread_st",
    "vol_growth_ch3", "cross_ratio",
    "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3",
    "sin_m", "cos_m", "tgt_summer", "tgt_monsoon",
    "thi_stress", "summer_lean_shock", "buffalo_share"
]

f_buf_ultra_pruned = [
    "diff1", "diff3", "price_accel",
    "dist_diff1", "dist_diff3", "spread_dist",
    "feed_ch3", "nielsen_bev_ch3",
    "summer_lean_shock", "thi_stress", "buffalo_share"
]

experiments_buf = [
    ("Baseline Ridge (Alpha=100, Unweighted)", f_buf_advanced, False, 100.0, 1.0, "ridge"),
    ("Advanced Feature Ridge (Alpha=100, Vol-Weighted)", f_buf_advanced, True, 100.0, 1.0, "ridge"),
    ("Ultra-Pruned Ridge (Alpha=100, Vol-Weighted)", f_buf_ultra_pruned, True, 100.0, 1.0, "ridge"),
    ("Ultra-Pruned Bayesian Ridge (Vol-Weighted)", f_buf_ultra_pruned, True, 100.0, 1.0, "bayesian"),
    ("Ultra-Pruned LightGBM (Vol-Weighted)", f_buf_ultra_pruned, True, 100.0, 1.0, "lgb")
]

res_buf = []
for name, f_set, v_wt, a_val, sh, m_type in experiments_buf:
    res = run_q1_pipeline("BUFFALO", f_set, use_vol_weighting=v_wt, alpha=a_val, shrink=sh, model_type=m_type)
    res["Experiment"] = name
    res_buf.append(res)
    print(f"  {name:50s} -> N+1={res['N+1 MAE']}, Q1={res['Q1 MAE']} (Gain={res['Gain vs Naive (%)']}%)")

df_buf_res = pd.DataFrame(res_buf).sort_values("Q1 MAE")

print("\n====================================================================")
print("TOP COW Q1 MODELS RANKED BY MAE:")
print(df_cow_res[["Experiment", "N+1 MAE", "N+2 MAE", "N+3 MAE", "Q1 MAE", "Gain vs Naive (%)", "Meets Target (<=5.0)"]].to_string())

print("\nTOP BUFFALO Q1 MODELS RANKED BY MAE:")
print(df_buf_res[["Experiment", "N+1 MAE", "N+2 MAE", "N+3 MAE", "Q1 MAE", "Gain vs Naive (%)"]].to_string())
print("====================================================================")

out_file = BASE_DIR / "Q1_Breakthrough_Optimization_Results.xlsx"
with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
    df_cow_res.to_excel(writer, sheet_name="Cow_Optimization", index=False)
    df_buf_res.to_excel(writer, sheet_name="Buffalo_Optimization", index=False)
print(f"Full report exported to: {out_file}")
