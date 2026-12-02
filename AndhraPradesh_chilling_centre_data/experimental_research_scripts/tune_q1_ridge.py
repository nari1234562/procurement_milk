# ==============================================================================
# TUNE_Q1_RIDGE.PY - DEEP Q1 RIDGE HYPERPARAMETER & FEATURE ABLATION SEARCH
# ==============================================================================
# Investigates how to optimize Ridge specifically for Q1 (Horizons 1, 2, 3):
# 1. Alphas: 0.1 to 1000.0
# 2. Recency half-life: 6, 9, 12, 18, 24, 36 months, None
# 3. Feature subsets: Full vs Momentum-focused vs No-stale-lags
# 4. Shrinkage damping factors: 0.50 to 1.00
# Evaluates on 2025 holdouts (47 CCs) to find the minimum possible Q1 MAE.
# ==============================================================================

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

BASE_DIR = Path(r"C:\Data_internal_external\AndhraPradesh_chilling_centre_data")
sys.path.append(str(BASE_DIR))

from compare_models_ap import load_data, TEST_ORIGINS, COW_HORIZON_FEATS, BUF_HORIZON_FEATS

cc_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf = load_data()


def evaluate_q1_ridge(mt: str, alpha: float, rec_wt: float, shrink_q1: float, feat_set_name: str, custom_feats: dict = None):
    feats_map = custom_feats if custom_feats else (COW_HORIZON_FEATS if mt == "COW" else BUF_HORIZON_FEATS)
    piv_r = piv_rate_cow if mt == "COW" else piv_rate_buf
    piv_v = piv_vol_cow if mt == "COW" else piv_vol_buf
    mt_tdf = tdf[tdf["milk_type"] == mt].copy()

    batch_q1 = []
    batch_n1 = []
    batch_n2 = []
    batch_n3 = []

    for o in TEST_ORIGINS:
        plants_in_origin = mt_tdf[mt_tdf["origin"] == o]["plant"].unique()
        active = [p for p in piv_r.columns if p in plants_in_origin and piv_r.loc[:o, p].iloc[-3:].notna().any()]
        if len(active) == 0:
            continue
        wts_dict = piv_v.loc[o, active].fillna(1.0).to_dict()

        preds_by_h = {}
        for h in [1, 2, 3]:
            h_feats = [f for f in feats_map[h] if f in mt_tdf.columns]
            train = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["target_month"] <= o) & mt_tdf["target"].notna()].copy()
            test = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["origin"] == o) & mt_tdf["plant"].isin(active)].copy()

            if len(train) < 5 or len(test) == 0:
                continue

            if rec_wt is not None:
                age = (o - train["target_month"]).dt.days / 30.4
                sample_weight = np.exp(-np.log(2.0) * age / rec_wt)
            else:
                sample_weight = np.ones(len(train))

            imp = SimpleImputer(strategy="median", keep_empty_features=True)
            X_tr = imp.fit_transform(train[h_feats])
            X_te = imp.transform(test[h_feats])

            scl = StandardScaler()
            X_tr_scl = scl.fit_transform(X_tr)
            X_te_scl = scl.transform(X_te)

            model = Ridge(alpha=alpha).fit(X_tr_scl, train["target"], sample_weight=sample_weight)
            pred_delta = model.predict(X_te_scl) * shrink_q1

            test["pred_rate"] = test["rate_t"] + pred_delta
            test["actual_rate"] = test["rate_t"] + test["target"]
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

        q_act, q_pred, q_wts = [], [], []
        for p in active:
            p_acts = [preds_by_h[h].loc[p, "actual_rate"] for h in [1, 2, 3] if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "actual_rate"])]
            p_preds = [preds_by_h[h].loc[p, "pred_rate"] for h in [1, 2, 3] if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "pred_rate"])]
            if len(p_acts) == 3 and len(p_preds) == 3:
                q_act.append(np.mean(p_acts))
                q_pred.append(np.mean(p_preds))
                q_wts.append(wts_dict.get(p, 1.0))
        if len(q_act) > 0:
            batch_q1.append(np.average(np.abs(np.array(q_pred) - np.array(q_act)), weights=q_wts))

    return {
        "Milk Type": mt,
        "Feature Set": feat_set_name,
        "Alpha": alpha,
        "Recency Half-Life": rec_wt if rec_wt else "None",
        "Shrink Q1": shrink_q1,
        "N+1 MAE": round(np.mean(batch_n1), 2) if batch_n1 else np.nan,
        "N+2 MAE": round(np.mean(batch_n2), 2) if batch_n2 else np.nan,
        "N+3 MAE": round(np.mean(batch_n3), 2) if batch_n3 else np.nan,
        "Q1 MAE": round(np.mean(batch_q1), 2) if batch_q1 else np.nan
    }


def run_q1_experiments():
    print("====================================================================")
    print("SEARCHING OPTIMAL RIDGE HYPERPARAMETERS & FEATURES SPECIFICALLY FOR Q1")
    print("====================================================================")

    # Feature Set Variants
    # 1. Full standard
    # 2. Clean Core (Drop 12m lag which can be noisy at 1m horizon)
    cow_clean_q1 = {
        1: ["diff1", "diff3", "st_diff1", "st_diff3", "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "dairy_gross_margin_spread", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"],
        2: ["diff1", "diff3", "st_diff1", "st_diff3", "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "dairy_gross_margin_spread", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"],
        3: ["diff1", "diff3", "st_diff1", "st_diff3", "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "dairy_gross_margin_spread", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"]
    }

    # 3. Micro-Momentum only
    cow_momentum_q1 = {
        1: ["diff1", "diff3", "st_diff1", "st_diff3", "spread_st", "sin_m", "cos_m"],
        2: ["diff1", "diff3", "st_diff1", "st_diff3", "spread_st", "sin_m", "cos_m"],
        3: ["diff1", "diff3", "st_diff1", "st_diff3", "spread_st", "sin_m", "cos_m"]
    }

    results = []

    # Test alphas
    alphas = [10.0, 50.0, 100.0, 200.0, 300.0, 500.0, 1000.0]
    recencies = [12.0, 18.0, 24.0, 36.0]
    shrinks = [0.70, 0.80, 0.85, 0.90, 1.00]

    print("\n--- Tuning Cow Q1 ---")
    # Sweep on full feature set
    for a in alphas:
        for r in [18.0, 24.0]:
            for s in [0.85, 1.0]:
                res = evaluate_q1_ridge("COW", a, r, s, "Full_Feature_Set")
                results.append(res)

    # Sweep on clean core features
    for a in [50.0, 100.0, 200.0, 300.0]:
        for s in [0.80, 0.85, 1.0]:
            res = evaluate_q1_ridge("COW", a, 24.0, s, "Clean_Core_No_12mLag", cow_clean_q1)
            results.append(res)

    # Sweep on momentum only
    for a in [50.0, 100.0, 200.0]:
        res = evaluate_q1_ridge("COW", a, 24.0, 1.0, "Momentum_Only", cow_momentum_q1)
        results.append(res)

    print("\n--- Tuning Buffalo Q1 ---")
    buf_clean_q1 = {
        1: ["diff1", "diff3", "st_diff1", "st_diff3", "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"],
        2: ["diff1", "diff3", "st_diff1", "st_diff3", "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"],
        3: ["diff1", "diff3", "st_diff1", "st_diff3", "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"]
    }
    for a in [50.0, 100.0, 200.0, 500.0]:
        for r in [12.0, 18.0]:
            for s in [0.85, 1.0]:
                res = evaluate_q1_ridge("BUFFALO", a, r, s, "Full_Feature_Set")
                results.append(res)
    for a in [100.0, 200.0]:
        res = evaluate_q1_ridge("BUFFALO", a, 12.0, 1.0, "Clean_Core_No_12mLag", buf_clean_q1)
        results.append(res)

    df_q1 = pd.DataFrame(results)

    print("\n====================================================================")
    print("TOP 10 RIDGE CONFIGURATIONS FOR COW Q1:")
    top_cow = df_q1[df_q1["Milk Type"] == "COW"].sort_values("Q1 MAE").head(10)
    print(top_cow.to_string())

    print("\n====================================================================")
    print("TOP 10 RIDGE CONFIGURATIONS FOR BUFFALO Q1:")
    top_buf = df_q1[df_q1["Milk Type"] == "BUFFALO"].sort_values("Q1 MAE").head(10)
    print(top_buf.to_string())

    out_file = BASE_DIR / "Ridge_Q1_Deep_Tuning_Results.xlsx"
    df_q1.to_excel(out_file, index=False)
    print(f"\nSaved deep Q1 tuning results to: {out_file}")

    return df_q1


if __name__ == "__main__":
    run_q1_experiments()
