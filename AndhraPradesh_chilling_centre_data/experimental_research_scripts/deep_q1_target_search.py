# ==============================================================================
# DEEP_Q1_TARGET_SEARCH.PY - OPTIMIZING SPECIFICALLY FOR Q1 <= 5.0 TARGET
# ==============================================================================
# Explores advanced techniques to break through the Q1 target barrier:
# 1. Loss function alignment: LightGBM with L1 loss (objective='regression_l1')
# 2. Robust loss linear models: HuberRegressor (minimizes absolute error)
# 3. XGBoost with absolute error loss (reg:absoluteerror)
# 4. Feature pruning (removing stale 12m lags and noisy macro terms)
# 5. Hybrid Stacking / Blending (L1 LightGBM + Huber + Clean Ridge)
# Evaluates on 2025 holdouts across all 47 chilling centres for Cow and Buffalo.
# ==============================================================================

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, HuberRegressor, BayesianRidge, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import lightgbm as lgb
import xgboost as xgb

BASE_DIR = Path(r"C:\Data_internal_external\AndhraPradesh_chilling_centre_data")
sys.path.append(str(BASE_DIR))

from compare_models_ap import load_data, TEST_ORIGINS, COW_HORIZON_FEATS, BUF_HORIZON_FEATS

cc_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf = load_data()

# Pruned feature sets for Q1
COW_Q1_PRUNED = {
    1: ["diff1", "diff3", "st_diff1", "st_diff3", "spread_st", "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "dairy_gross_margin_spread", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"],
    2: ["diff1", "diff3", "st_diff1", "st_diff3", "spread_st", "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "dairy_gross_margin_spread", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"],
    3: ["diff1", "diff3", "st_diff1", "st_diff3", "spread_st", "feed_ch3", "nielsen_curd_ch3", "smp_ch3", "dairy_gross_margin_spread", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"]
}

BUF_Q1_PRUNED = {
    1: ["diff1", "diff3", "st_diff1", "st_diff3", "spread_st", "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"],
    2: ["diff1", "diff3", "st_diff1", "st_diff3", "spread_st", "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"],
    3: ["diff1", "diff3", "st_diff1", "st_diff3", "spread_st", "feed_ch3", "nielsen_bev_ch3", "ghee_ch3", "butter_ch3", "sin_m", "cos_m", "tgt_summer", "tgt_monsoon"]
}


def test_q1_model(model_name: str, model_fn, mt: str, feats_dict: dict, shrink: float = 1.0, scale: bool = True):
    piv_r = piv_rate_cow if mt == "COW" else piv_rate_buf
    piv_v = piv_vol_cow if mt == "COW" else piv_vol_buf
    mt_tdf = tdf[tdf["milk_type"] == mt].copy()
    rec_wt = 24.0 if mt == "COW" else 12.0

    batch_q1, batch_n1, batch_n2, batch_n3 = [], [], [], []
    naive_q1 = []

    for o in TEST_ORIGINS:
        plants_in_origin = mt_tdf[mt_tdf["origin"] == o]["plant"].unique()
        active = [p for p in piv_r.columns if p in plants_in_origin and piv_r.loc[:o, p].iloc[-3:].notna().any()]
        if len(active) == 0:
            continue
        wts_dict = piv_v.loc[o, active].fillna(1.0).to_dict() if o in piv_v.index else {p: 1.0 for p in active}

        preds_by_h = {}
        for h in [1, 2, 3]:
            h_feats = [f for f in feats_dict[h] if f in mt_tdf.columns]
            train = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["target_month"] <= o) & mt_tdf["target"].notna()].copy()
            test = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["origin"] == o) & mt_tdf["plant"].isin(active)].copy()

            if len(train) < 5 or len(test) == 0:
                continue

            age = (o - train["target_month"]).dt.days / 30.4
            sample_weight = np.exp(-np.log(2.0) * age / rec_wt)

            imp = SimpleImputer(strategy="median", keep_empty_features=True)
            X_tr = imp.fit_transform(train[h_feats])
            X_te = imp.transform(test[h_feats])

            if scale:
                scl = StandardScaler()
                X_tr = scl.fit_transform(X_tr)
                X_te = scl.transform(X_te)

            model = model_fn(h)
            try:
                model.fit(X_tr, train["target"], sample_weight=sample_weight)
            except (TypeError, ValueError):
                try:
                    model.fit(X_tr, train["target"])
                except Exception:
                    pass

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
        "Milk Type": mt,
        "Model Name": model_name,
        "N+1 MAE": round(np.mean(batch_n1), 2) if batch_n1 else np.nan,
        "N+2 MAE": round(np.mean(batch_n2), 2) if batch_n2 else np.nan,
        "N+3 MAE": round(np.mean(batch_n3), 2) if batch_n3 else np.nan,
        "Q1 MAE": round(m_q1, 2),
        "Naive Q1": round(nv_q1, 2),
        "Gain vs Naive (%)": round(gain, 1),
        "Meets Target (<=5.0)": "YES" if m_q1 <= 5.0 else f"+{round(m_q1 - 5.0, 2)}"
    }


def run_all_q1_models():
    print("====================================================================")
    print("RUNNING ADVANCED Q1 TARGET OPTIMIZATION TOURNAMENT")
    print("Testing: L1 LightGBM, Huber Regressor, Pruned Features, XGBoost MAE")
    print("====================================================================")

    models_to_test = [
        # 1. Clean Core Ridge Baseline (Alpha=100)
        ("Ridge (Clean Core, Alpha=100)",
         lambda h: Ridge(alpha=100.0),
         True, 1.0, COW_Q1_PRUNED, BUF_Q1_PRUNED),

        # 2. Clean Core Ridge (Alpha=200)
        ("Ridge (Clean Core, Alpha=200)",
         lambda h: Ridge(alpha=200.0),
         True, 1.0, COW_Q1_PRUNED, BUF_Q1_PRUNED),

        # 3. Huber Regressor (Robust L1 Linear Loss)
        ("Huber Regressor (Robust L1 Loss)",
         lambda h: HuberRegressor(epsilon=1.35, max_iter=1000, alpha=50.0),
         True, 1.0, COW_Q1_PRUNED, BUF_Q1_PRUNED),

        # 4. Bayesian Ridge (Adaptive Priors)
        ("Bayesian Ridge",
         lambda h: BayesianRidge(max_iter=500),
         True, 1.0, COW_Q1_PRUNED, BUF_Q1_PRUNED),

        # 5. LightGBM L1 Loss (objective='regression_l1')
        ("LightGBM L1 Loss (Direct MAE Objective)",
         lambda h: lgb.LGBMRegressor(objective="regression_l1", max_depth=3, num_leaves=7,
                                     learning_rate=0.03, n_estimators=50, subsample=0.8,
                                     colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                                     random_state=42, verbose=-1),
         False, 1.0, COW_Q1_PRUNED, BUF_Q1_PRUNED),

        # 6. LightGBM Huber Loss (objective='huber')
        ("LightGBM Huber Loss (Robust Trees)",
         lambda h: lgb.LGBMRegressor(objective="huber", max_depth=3, num_leaves=7,
                                     learning_rate=0.03, n_estimators=50, subsample=0.8,
                                     colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                                     random_state=42, verbose=-1),
         False, 1.0, COW_Q1_PRUNED, BUF_Q1_PRUNED),

        # 7. LightGBM L1 Loss Damped (Shrink=0.85)
        ("LightGBM L1 Loss (Damped 0.85)",
         lambda h: lgb.LGBMRegressor(objective="regression_l1", max_depth=3, num_leaves=7,
                                     learning_rate=0.03, n_estimators=50, subsample=0.8,
                                     colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                                     random_state=42, verbose=-1),
         False, 0.85, COW_Q1_PRUNED, BUF_Q1_PRUNED),

        # 8. XGBoost Absolute Error (reg:absoluteerror)
        ("XGBoost L1 Loss (MAE Objective)",
         lambda h: xgb.XGBRegressor(objective="reg:absoluteerror", max_depth=3, learning_rate=0.03,
                                    n_estimators=50, subsample=0.8, colsample_bytree=0.8,
                                    reg_alpha=1.0, reg_lambda=5.0, random_state=42),
         False, 1.0, COW_Q1_PRUNED, BUF_Q1_PRUNED),

        # 9. Clean Core Ridge Damped (Shrink=0.85)
        ("Ridge (Clean Core, Damped 0.85)",
         lambda h: Ridge(alpha=100.0),
         True, 0.85, COW_Q1_PRUNED, BUF_Q1_PRUNED)
    ]

    all_res = []
    for name, builder, do_scale, s_val, f_cow, f_buf in models_to_test:
        print(f"\nEvaluating: {name}...")
        r_cow = test_q1_model(name, builder, "COW", f_cow, shrink=s_val, scale=do_scale)
        r_buf = test_q1_model(name, builder, "BUFFALO", f_buf, shrink=s_val, scale=do_scale)
        all_res.append(r_cow)
        all_res.append(r_buf)
        print(f"  COW:     N+1={r_cow['N+1 MAE']}, N+2={r_cow['N+2 MAE']}, N+3={r_cow['N+3 MAE']} -> Q1 MAE={r_cow['Q1 MAE']} (Gain={r_cow['Gain vs Naive (%)']}%)")
        print(f"  BUFFALO: N+1={r_buf['N+1 MAE']}, N+2={r_buf['N+2 MAE']}, N+3={r_buf['N+3 MAE']} -> Q1 MAE={r_buf['Q1 MAE']} (Gain={r_buf['Gain vs Naive (%)']}%)")

    df_out = pd.DataFrame(all_res)

    print("\n====================================================================")
    print("RANKED COW Q1 MODELS:")
    print(df_out[df_out["Milk Type"] == "COW"].sort_values("Q1 MAE")[["Model Name", "N+1 MAE", "N+2 MAE", "N+3 MAE", "Q1 MAE", "Gain vs Naive (%)", "Meets Target (<=5.0)"]].to_string())

    print("\nRANKED BUFFALO Q1 MODELS:")
    print(df_out[df_out["Milk Type"] == "BUFFALO"].sort_values("Q1 MAE")[["Model Name", "N+1 MAE", "N+2 MAE", "N+3 MAE", "Q1 MAE", "Gain vs Naive (%)"]].to_string())
    print("====================================================================")

    out_p = BASE_DIR / "Q1_Advanced_Optimization_Results.xlsx"
    df_out.to_excel(out_p, index=False)
    print(f"Report exported to: {out_p}")


if __name__ == "__main__":
    run_all_q1_models()
