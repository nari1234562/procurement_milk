# stepwise_optimizer.py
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

# District rates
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
piv_tot_vol = cc_df.pivot(index="Month", columns="Plant", values="Total Qty (Ltr)")

records = {}
for t_idx, t in enumerate(months):
    m_num = t.month
    for p in plants:
        dist = plant_meta.get(p, "Unknown")
        rc = piv_rate_cow.loc[t, p] if (t in piv_rate_cow.index and p in piv_rate_cow.columns) else np.nan
        rb = piv_rate_buf.loc[t, p] if (t in piv_rate_buf.index and p in piv_rate_buf.columns) else np.nan

        dist_rc = piv_dist_c.loc[t, dist] if (t in piv_dist_c.index and dist in piv_dist_c.columns) else rc
        dist_d1 = (dist_rc - piv_dist_c.loc[months[t_idx-1], dist]) if (t_idx >= 1 and dist in piv_dist_c.columns and pd.notna(piv_dist_c.loc[months[t_idx-1], dist])) else 0.0
        dist_d3 = (dist_rc - piv_dist_c.loc[months[t_idx-3], dist]) if (t_idx >= 3 and dist in piv_dist_c.columns and pd.notna(piv_dist_c.loc[months[t_idx-3], dist])) else 0.0

        d1 = (rc - piv_rate_cow.loc[months[t_idx-1], p]) if (t_idx >= 1 and pd.notna(piv_rate_cow.loc[months[t_idx-1], p])) else 0.0
        d2 = (piv_rate_cow.loc[months[t_idx-1], p] - piv_rate_cow.loc[months[t_idx-2], p]) if (t_idx >= 2 and pd.notna(piv_rate_cow.loc[months[t_idx-1], p]) and pd.notna(piv_rate_cow.loc[months[t_idx-2], p])) else d1
        accel = d1 - d2

        spread_dist = (rc - dist_rc) if (pd.notna(rc) and pd.notna(dist_rc)) else 0.0

        c_sub = cc_df[(cc_df["Month"] == t) & (cc_df["Plant"] == p)]
        thi_val = c_sub["thi"].values[0] if len(c_sub) > 0 else 70.0
        thi_stress = max(0.0, thi_val - 72.0)
        summer_shock = 1.0 if m_num in [3, 4, 5] else 0.0

        cross_ratio = (rb / rc) if (pd.notna(rb) and pd.notna(rc) and rc > 0) else 2.70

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
            "cross_ratio": cross_ratio,
            "vol_growth_ch3": vol_growth,
            "thi_stress": thi_stress,
            "summer_lean_shock": summer_shock,
            "buffalo_share": buf_share,
            "species_vol": c_vol
        }

tdf["Month_dt"] = pd.to_datetime(tdf["origin"])
for col in ["dist_diff1", "dist_diff3", "spread_dist", "price_accel", "cross_ratio", "vol_growth_ch3", "thi_stress", "summer_lean_shock", "buffalo_share", "species_vol"]:
    tdf[col] = [records.get((r["Month_dt"], r["plant"], r["milk_type"]), {}).get(col, 0.0) for _, r in tdf.iterrows()]

def evaluate_feats(feats, model_type="ridge", alpha=100.0):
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

            if model_type == "ridge":
                m = Ridge(alpha=alpha).fit(X_tr_scl, train["target"], sample_weight=sample_weight)
                pred_delta = m.predict(X_te_scl)
            elif model_type == "lgb":
                m = lgb.LGBMRegressor(max_depth=3, num_leaves=7, learning_rate=0.03, n_estimators=60,
                                      subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                                      random_state=42, verbose=-1).fit(X_tr, train["target"], sample_weight=sample_weight)
                pred_delta = m.predict(X_te)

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

# Forward selection starting from base
current_feats = ["diff1", "diff3", "st_diff1", "st_diff3", "spread_st", "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "dairy_gross_margin_spread", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"]
pool = ["buffalo_share", "cross_ratio", "vol_growth_ch3", "summer_lean_shock", "dist_diff3", "spread_dist", "thi_stress", "dist_diff1", "price_accel"]

print("Starting Greedy Forward Feature Selection...")
best_q1 = evaluate_feats(current_feats, "ridge")["Q1"]
print(f"Base Features ({len(current_feats)}): Q1 = {best_q1}")

history = []
while pool:
    best_candidate = None
    best_candidate_score = best_q1
    candidate_details = None

    for cand in pool:
        trial_feats = current_feats + [cand]
        res = evaluate_feats(trial_feats, "ridge")
        if res["Q1"] < best_candidate_score:
            best_candidate_score = res["Q1"]
            best_candidate = cand
            candidate_details = res

    if best_candidate and best_candidate_score < best_q1:
        current_feats.append(best_candidate)
        pool.remove(best_candidate)
        best_q1 = best_candidate_score
        print(f"  + Added '{best_candidate}': New Q1 = {best_q1} (N+1={candidate_details['N+1']})")
        history.append({"Added": best_candidate, "Total_Feats": len(current_feats), **candidate_details})
    else:
        print("No further improvements found. Stopping.")
        break

print(f"\nFinal Optimized Feature Set ({len(current_feats)} features):")
print(current_feats)
res_final_ridge = evaluate_feats(current_feats, "ridge")
print(f"Final Ridge: Q1={res_final_ridge['Q1']}, N+1={res_final_ridge['N+1']}, N+2={res_final_ridge['N+2']}, N+3={res_final_ridge['N+3']}")

res_final_lgb = evaluate_feats(current_feats, "lgb")
print(f"Final LightGBM on same features: Q1={res_final_lgb['Q1']}, N+1={res_final_lgb['N+1']}, N+2={res_final_lgb['N+2']}, N+3={res_final_lgb['N+3']}")

# Test with various alpha values on final features
print("\nTuning Ridge Alpha on Final Selected Features:")
for a in [25.0, 50.0, 100.0, 150.0, 200.0, 300.0]:
    r_a = evaluate_feats(current_feats, "ridge", alpha=a)
    print(f"  Alpha={a:5.1f} -> Q1={r_a['Q1']}, N+1={r_a['N+1']}, N+2={r_a['N+2']}, N+3={r_a['N+3']} (Gain={r_a['Gain']}%)")
