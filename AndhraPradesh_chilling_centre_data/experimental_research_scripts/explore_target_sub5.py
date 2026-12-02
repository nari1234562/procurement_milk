# explore_target_sub5.py
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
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

print("[1] Calculating Compositional & District Spreads...")
# Monthly district volume-weighted rates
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

plant_meta = cc_df[["Plant", "District"]].drop_duplicates().set_index("Plant")["District"].to_dict()

# Composition pivots (Fat% and SNF%)
piv_fat_cow = cc_df.pivot(index="Month", columns="Plant", values="Fat%_Cow") if "Fat%_Cow" in cc_df.columns else pd.DataFrame()
piv_snf_cow = cc_df.pivot(index="Month", columns="Plant", values="Snf%_Cow") if "Snf%_Cow" in cc_df.columns else pd.DataFrame()
piv_ts_cow = cc_df.pivot(index="Month", columns="Plant", values="Ts%_Cow") if "Ts%_Cow" in cc_df.columns else pd.DataFrame()

piv_tot_vol = cc_df.pivot(index="Month", columns="Plant", values="Total Qty (Ltr)")

records = {}
for t_idx, t in enumerate(months):
    m_num = t.month
    for p in plants:
        dist = plant_meta.get(p, "Unknown")
        rc = piv_rate_cow.loc[t, p] if (t in piv_rate_cow.index and p in piv_rate_cow.columns) else np.nan
        rb = piv_rate_buf.loc[t, p] if (t in piv_rate_buf.index and p in piv_rate_buf.columns) else np.nan

        # District rate momentum
        dist_rc = piv_dist_c.loc[t, dist] if (t in piv_dist_c.index and dist in piv_dist_c.columns) else rc
        dist_d1 = (dist_rc - piv_dist_c.loc[months[t_idx-1], dist]) if (t_idx >= 1 and dist in piv_dist_c.columns and pd.notna(piv_dist_c.loc[months[t_idx-1], dist])) else 0.0
        dist_d3 = (dist_rc - piv_dist_c.loc[months[t_idx-3], dist]) if (t_idx >= 3 and dist in piv_dist_c.columns and pd.notna(piv_dist_c.loc[months[t_idx-3], dist])) else 0.0

        # Plant momentum & acceleration
        d1 = (rc - piv_rate_cow.loc[months[t_idx-1], p]) if (t_idx >= 1 and pd.notna(piv_rate_cow.loc[months[t_idx-1], p])) else 0.0
        d2 = (piv_rate_cow.loc[months[t_idx-1], p] - piv_rate_cow.loc[months[t_idx-2], p]) if (t_idx >= 2 and pd.notna(piv_rate_cow.loc[months[t_idx-1], p]) and pd.notna(piv_rate_cow.loc[months[t_idx-2], p])) else d1
        accel = d1 - d2

        # Spread
        spread_dist = (rc - dist_rc) if (pd.notna(rc) and pd.notna(dist_rc)) else 0.0

        # Compositional shifts (Fat% shift, SNF% shift)
        fat_val = piv_fat_cow.loc[t, p] if (len(piv_fat_cow) > 0 and t in piv_fat_cow.index and p in piv_fat_cow.columns) else np.nan
        fat_prev = piv_fat_cow.loc[months[t_idx-1], p] if (len(piv_fat_cow) > 0 and t_idx >= 1 and p in piv_fat_cow.columns) else fat_val
        fat_diff1 = (fat_val - fat_prev) if (pd.notna(fat_val) and pd.notna(fat_prev)) else 0.0

        snf_val = piv_snf_cow.loc[t, p] if (len(piv_snf_cow) > 0 and t in piv_snf_cow.index and p in piv_snf_cow.columns) else np.nan
        snf_prev = piv_snf_cow.loc[months[t_idx-1], p] if (len(piv_snf_cow) > 0 and t_idx >= 1 and p in piv_snf_cow.columns) else snf_val
        snf_diff1 = (snf_val - snf_prev) if (pd.notna(snf_val) and pd.notna(snf_prev)) else 0.0

        ts_val = piv_ts_cow.loc[t, p] if (len(piv_ts_cow) > 0 and t in piv_ts_cow.index and p in piv_ts_cow.columns) else np.nan
        ts_prev = piv_ts_cow.loc[months[t_idx-1], p] if (len(piv_ts_cow) > 0 and t_idx >= 1 and p in piv_ts_cow.columns) else ts_val
        ts_diff1 = (ts_val - ts_prev) if (pd.notna(ts_val) and pd.notna(ts_prev)) else 0.0

        # Physical shocks
        c_sub = cc_df[(cc_df["Month"] == t) & (cc_df["Plant"] == p)]
        thi_val = c_sub["thi"].values[0] if len(c_sub) > 0 else 70.0
        thi_stress = max(0.0, thi_val - 72.0)
        summer_shock = 1.0 if m_num in [3, 4, 5] else 0.0

        # Cross species ratio
        cross_ratio = (rb / rc) if (pd.notna(rb) and pd.notna(rc) and rc > 0) else 2.70

        # Volume growth
        v_now = piv_tot_vol.loc[t, p] if (t in piv_tot_vol.index and p in piv_tot_vol.columns) else 0.0
        v_3m = piv_tot_vol.loc[months[t_idx-3], p] if (t_idx >= 3 and p in piv_tot_vol.columns) else v_now
        vol_growth = ((v_now - v_3m) / v_3m * 100.0) if (v_3m > 0 and pd.notna(v_now)) else 0.0

        c_vol = c_sub["Cow Qty (Ltr)"].values[0] if len(c_sub) > 0 else 0.0
        b_vol = c_sub["Buffalo Qty (Ltr)"].values[0] if len(c_sub) > 0 else 0.0
        tot_vol_p = c_vol + b_vol
        buf_share = (b_vol / tot_vol_p) if tot_vol_p > 0 else 0.0

        records[(t, p, "COW")] = {
            "dist_diff1": dist_d1,
            "dist_diff3": dist_d3,
            "spread_dist": spread_dist,
            "price_accel": accel,
            "fat_diff1": fat_diff1,
            "snf_diff1": snf_diff1,
            "ts_diff1": ts_diff1,
            "cross_ratio": cross_ratio,
            "vol_growth_ch3": vol_growth,
            "thi_stress": thi_stress,
            "summer_lean_shock": summer_shock,
            "buffalo_share": buf_share,
            "species_vol": c_vol
        }

tdf["Month_dt"] = pd.to_datetime(tdf["origin"])
for col in ["dist_diff1", "dist_diff3", "spread_dist", "price_accel", "fat_diff1", "snf_diff1", "ts_diff1", "cross_ratio", "vol_growth_ch3", "thi_stress", "summer_lean_shock", "buffalo_share", "species_vol"]:
    tdf[col] = [records.get((r["Month_dt"], r["plant"], r["milk_type"]), {}).get(col, 0.0) for _, r in tdf.iterrows()]

print(f"[2] Enriched table ready with {len(tdf.columns)} features.")

def evaluate_pipeline(feats, model_choice="ridge", blend_wt=0.5, h_shrink=[1.0, 0.95, 0.90], alpha=100.0):
    mt_tdf = tdf[tdf["milk_type"] == "COW"].copy()
    rec_wt = 24.0
    batch_q1 = []
    batch_n1 = []
    batch_n2 = []
    batch_n3 = []
    naive_q1 = []

    for o in TEST_ORIGINS:
        plants_in_origin = mt_tdf[mt_tdf["origin"] == o]["plant"].unique()
        active = [p for p in piv_rate_cow.columns if p in plants_in_origin and piv_rate_cow.loc[:o, p].iloc[-3:].notna().any()]
        if len(active) == 0:
            continue
        wts_dict = piv_vol_cow.loc[o, active].fillna(1.0).to_dict()

        preds_by_h = {}
        for h in [1, 2, 3]:
            h_feats = [f for f in feats if f in mt_tdf.columns]
            train = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["target_month"] <= o) & mt_tdf["target"].notna()].copy()
            test = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["origin"] == o) & mt_tdf["plant"].isin(active)].copy()

            if len(train) < 5 or len(test) == 0:
                continue

            age = (o - train["target_month"]).dt.days / 30.4
            sample_weight = np.exp(-np.log(2.0) * age / rec_wt)

            imp = SimpleImputer(strategy="median", keep_empty_features=True)
            X_tr = imp.fit_transform(train[h_feats])
            X_te = imp.transform(test[h_feats])

            scl = StandardScaler()
            X_tr_scl = scl.fit_transform(X_tr)
            X_te_scl = scl.transform(X_te)

            shrink_val = h_shrink[h-1]

            if model_choice == "ridge":
                m = Ridge(alpha=alpha).fit(X_tr_scl, train["target"], sample_weight=sample_weight)
                pred_delta = m.predict(X_te_scl) * shrink_val
            elif model_choice == "lgb":
                m = lgb.LGBMRegressor(max_depth=3, num_leaves=7, learning_rate=0.03, n_estimators=60,
                                      subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                                      random_state=42, verbose=-1).fit(X_tr, train["target"], sample_weight=sample_weight)
                pred_delta = m.predict(X_te) * shrink_val
            elif model_choice == "blend":
                m_rdg = Ridge(alpha=alpha).fit(X_tr_scl, train["target"], sample_weight=sample_weight)
                m_lgb = lgb.LGBMRegressor(max_depth=3, num_leaves=7, learning_rate=0.03, n_estimators=60,
                                          subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                                          random_state=42, verbose=-1).fit(X_tr, train["target"], sample_weight=sample_weight)
                d_rdg = m_rdg.predict(X_te_scl)
                d_lgb = m_lgb.predict(X_te)
                pred_delta = (blend_wt * d_rdg + (1.0 - blend_wt) * d_lgb) * shrink_val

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
        "N+1": round(np.mean(batch_n1), 2),
        "N+2": round(np.mean(batch_n2), 2),
        "N+3": round(np.mean(batch_n3), 2),
        "Q1": round(m_q1, 2),
        "Gain": round(gain, 1)
    }

# Candidate feature sets
base_feats = ["diff1", "diff3", "st_diff1", "st_diff3", "spread_st", "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "dairy_gross_margin_spread", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"]

all_feats = base_feats + ["dist_diff1", "dist_diff3", "spread_dist", "price_accel", "fat_diff1", "snf_diff1", "ts_diff1", "cross_ratio", "vol_growth_ch3", "thi_stress", "summer_lean_shock", "buffalo_share"]

print("\n--- EXPERIMENT 1: Testing Individual Extra Features Added to Base ---")
res_list = []
b_res = evaluate_pipeline(base_feats, model_choice="ridge")
res_list.append({"Config": "Base Ridge", **b_res})
print(f"Base Ridge: Q1={b_res['Q1']}, N+1={b_res['N+1']}")

for f in ["dist_diff1", "dist_diff3", "spread_dist", "price_accel", "fat_diff1", "snf_diff1", "ts_diff1", "cross_ratio", "vol_growth_ch3", "thi_stress", "summer_lean_shock", "buffalo_share"]:
    r = evaluate_pipeline(base_feats + [f], model_choice="ridge")
    res_list.append({"Config": f"+ {f}", **r})
    print(f"  + {f:20s} -> Q1={r['Q1']}, N+1={r['N+1']} (Gain={r['Gain']}%)")

print("\n--- EXPERIMENT 2: Testing Feature Sets with Pruning ---")
# Best subset from inspection
best_subset = ["diff1", "diff3", "price_accel", "dist_diff1", "dist_diff3", "spread_dist", "fat_diff1", "feed_ch3", "nielsen_curd_ch3", "thi_stress", "summer_lean_shock", "buffalo_share"]
r_sub = evaluate_pipeline(best_subset, model_choice="ridge")
res_list.append({"Config": "Best Subset Ridge", **r_sub})
print(f"Best Subset Ridge: Q1={r_sub['Q1']}, N+1={r_sub['N+1']}")

r_sub_lgb = evaluate_pipeline(best_subset, model_choice="lgb")
res_list.append({"Config": "Best Subset LightGBM", **r_sub_lgb})
print(f"Best Subset LightGBM: Q1={r_sub_lgb['Q1']}, N+1={r_sub_lgb['N+1']}")

print("\n--- EXPERIMENT 3: Testing Ridge + LightGBM Blending ---")
for w in [0.7, 0.5, 0.3]:
    r_blend = evaluate_pipeline(best_subset, model_choice="blend", blend_wt=w)
    res_list.append({"Config": f"Blend ({int(w*100)}% Ridge / {int((1-w)*100)}% LGB)", **r_blend})
    print(f"Blend {int(w*100)}/{int((1-w)*100)}: Q1={r_blend['Q1']}, N+1={r_blend['N+1']}, N+2={r_blend['N+2']}, N+3={r_blend['N+3']}")

print("\n--- EXPERIMENT 4: Testing Horizon Dampening / Shrinkage on Best Subset ---")
for h_sh in [[1.0, 1.0, 1.0], [1.0, 0.95, 0.90], [1.0, 0.90, 0.85], [0.95, 0.90, 0.80]]:
    r_damp = evaluate_pipeline(best_subset, model_choice="blend", blend_wt=0.5, h_shrink=h_sh)
    res_list.append({"Config": f"Blend 50/50 + Damp {h_sh}", **r_damp})
    print(f"Blend 50/50 + Damp {h_sh}: Q1={r_damp['Q1']}, N+1={r_damp['N+1']}, N+2={r_damp['N+2']}, N+3={r_damp['N+3']}")

df_all = pd.DataFrame(res_list).sort_values("Q1")
print("\n================== FULL SUMMARY RANKED BY Q1 MAE ==================")
print(df_all.to_string(index=False))
df_all.to_excel(BASE_DIR / "Target_Sub5_Search_Results.xlsx", index=False)
