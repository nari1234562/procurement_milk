# test_q2_push.py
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
tdf["Month_dt"] = pd.to_datetime(tdf["origin"])
mt_tdf = tdf[tdf["milk_type"] == "COW"].copy()

print("Testing Q2 (N+4, N+5, N+6) tuning on Cow...")

def evaluate_q2(feats, alpha=100.0, rec_wt=24.0, shrink_q2=1.0, model_type="ridge"):
    batch_n4, batch_n5, batch_n6, batch_q2 = [], [], [], []
    naive_q2 = []

    for o in TEST_ORIGINS:
        plants_in_origin = mt_tdf[mt_tdf["origin"] == o]["plant"].unique()
        active = [p for p in piv_rate_cow.columns if p in plants_in_origin and piv_rate_cow.loc[:o, p].iloc[-3:].notna().any()]
        if len(active) == 0:
            continue
        wts_dict = piv_vol_cow.loc[o, active].fillna(1.0).to_dict()

        preds_by_h = {}
        for h in [4, 5, 6]:
            h_feats = [f for f in feats if f in mt_tdf.columns]
            train = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["target_month"] <= o) & mt_tdf["target"].notna()].copy()
            test = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["origin"] == o) & mt_tdf["plant"].isin(active)].copy()

            if len(train) < 5 or len(test) == 0:
                continue

            age = (o - train["target_month"]).dt.days / 30.4
            sample_weight = np.exp(-np.log(2.0) * age / rec_wt) if rec_wt else np.ones(len(train))

            imp = SimpleImputer(strategy="median", keep_empty_features=True)
            X_tr = imp.fit_transform(train[h_feats])
            X_te = imp.transform(test[h_feats])

            scl = StandardScaler()
            X_tr_scl = scl.fit_transform(X_tr)
            X_te_scl = scl.transform(X_te)

            if model_type == "ridge":
                m = Ridge(alpha=alpha).fit(X_tr_scl, train["target"], sample_weight=sample_weight)
                pred_delta = m.predict(X_te_scl) * shrink_q2
            elif model_type == "lgb":
                m = lgb.LGBMRegressor(max_depth=3, num_leaves=7, learning_rate=0.03, n_estimators=60,
                                      subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                                      random_state=42, verbose=-1).fit(X_tr, train["target"], sample_weight=sample_weight)
                pred_delta = m.predict(X_te) * shrink_q2

            test["pred_rate"] = test["rate_t"] + pred_delta
            test["actual_rate"] = test["rate_t"] + test["target"]
            test["naive_rate"] = test["rate_t"]
            preds_by_h[h] = test.set_index("plant")

            v_t = test.dropna(subset=["actual_rate", "pred_rate"])
            if len(v_t) > 0:
                w = [wts_dict.get(p, 1.0) for p in v_t["plant"]]
                err = np.average(np.abs(v_t["pred_rate"] - v_t["actual_rate"]), weights=w)
                if h == 4: batch_n4.append(err)
                elif h == 5: batch_n5.append(err)
                elif h == 6: batch_n6.append(err)

        q_act, q_pred, q_naive, q_wts = [], [], [], []
        for p in active:
            p_acts = [preds_by_h[h].loc[p, "actual_rate"] for h in [4, 5, 6] if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "actual_rate"])]
            p_preds = [preds_by_h[h].loc[p, "pred_rate"] for h in [4, 5, 6] if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "pred_rate"])]
            p_naives = [preds_by_h[h].loc[p, "naive_rate"] for h in [4, 5, 6] if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "naive_rate"])]
            if len(p_acts) == 3 and len(p_preds) == 3:
                q_act.append(np.mean(p_acts))
                q_pred.append(np.mean(p_preds))
                q_naive.append(np.mean(p_naives))
                q_wts.append(wts_dict.get(p, 1.0))
        if len(q_act) > 0:
            batch_q2.append(np.average(np.abs(np.array(q_pred) - np.array(q_act)), weights=q_wts))
            naive_q2.append(np.average(np.abs(np.array(q_naive) - np.array(q_act)), weights=q_wts))

    m_q2 = np.mean(batch_q2) if batch_q2 else np.nan
    nv_q2 = np.mean(naive_q2) if naive_q2 else np.nan
    gain = ((nv_q2 - m_q2) / nv_q2 * 100.0) if pd.notna(nv_q2) and nv_q2 > 0 else 0.0

    return {
        "N+4": round(np.mean(batch_n4), 2),
        "N+5": round(np.mean(batch_n5), 2),
        "N+6": round(np.mean(batch_n6), 2),
        "Q2": round(m_q2, 2),
        "Gain": round(gain, 1)
    }

# Candidate feature sets for Q2
f_q2_macro = ["diff1", "diff3", "diff6", "st_diff1", "st_diff3", "st_diff6", "feed_ch3", "nielsen_curd_ch3", "nielsen_bev_ch3", "smp_ch3", "smp_ch6", "cpi_ch3", "crude_ch3", "dairy_gross_margin_spread", "festive_demand_flag", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"]

f_q2_enriched = f_q2_macro + ["dist_diff3", "spread_dist", "spread_st", "vol_growth_ch3", "buffalo_share"]

print("--- Testing Alpha on Enriched Features ---")
for a in [25.0, 50.0, 100.0, 200.0, 300.0, 500.0]:
    r = evaluate_q2(f_q2_enriched, alpha=a)
    print(f"Alpha={a:5.1f} -> Q2={r['Q2']} (N+4={r['N+4']}, N+5={r['N+5']}, N+6={r['N+6']}, Gain={r['Gain']}%)")

print("\n--- Testing Shrink / Dampening on Q2 ---")
for sh in [1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70]:
    r = evaluate_q2(f_q2_enriched, alpha=100.0, shrink_q2=sh)
    print(f"Shrink={sh:4.2f} -> Q2={r['Q2']} (N+4={r['N+4']}, N+5={r['N+5']}, N+6={r['N+6']}, Gain={r['Gain']}%)")

print("\n--- Testing Macro-Only vs Enriched Features ---")
print("Macro-only:", evaluate_q2(f_q2_macro, alpha=100.0))
print("Enriched:", evaluate_q2(f_q2_enriched, alpha=100.0))
