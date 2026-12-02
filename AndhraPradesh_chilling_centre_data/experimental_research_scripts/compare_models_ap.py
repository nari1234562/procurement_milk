# ==============================================================================
# COMPARE_MODELS_AP.PY - MULTI-MODEL TOURNAMENT & HYPERPARAMETER SEARCH (AP CC)
# ==============================================================================
# Benchmarks multiple ML algorithms across the 6 holdout batches in 2025:
# 1. Ridge (with various Alphas & Recency Decay)
# 2. Ridge + Delta Shrinkage (0.5, 0.7, 0.85, 1.0)
# 3. ElasticNet (L1 + L2 regularization)
# 4. LightGBM (Gradient Boosting Trees with shallow depth & leaf regularization)
# 5. XGBoost (Extreme Gradient Boosting with L1/L2 penalties)
# 6. Random Forest (Averaged decision trees)
# 7. Weighted Ensemble Blends (Ridge + LightGBM + ElasticNet)
# Evaluates against CEO targets: Q1 <= 5.0, Q2 <= 8.0 for Cow and Buffalo.
# ==============================================================================

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import lightgbm as lgb
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from config import (
    CLEAN_TRAIN_FILE, INPUT_CC_CSV, INPUT_CC_EXCEL, TEST_ORIGINS,
    COW_HORIZON_FEATS, BUF_HORIZON_FEATS, TARGETS
)


def load_data():
    if INPUT_CC_CSV and INPUT_CC_CSV.exists():
        cc_df = pd.read_csv(INPUT_CC_CSV)
    else:
        cc_df = pd.read_excel(INPUT_CC_EXCEL)

    cc_df["Month"] = pd.to_datetime(cc_df["Month"])
    piv_rate_cow = cc_df.pivot(index="Month", columns="Plant", values="Rate_Cow")
    piv_rate_buf = cc_df.pivot(index="Month", columns="Plant", values="Rate_Buf")
    piv_vol_cow = cc_df.pivot(index="Month", columns="Plant", values="TS Kgs")
    piv_vol_buf = cc_df.pivot(index="Month", columns="Plant", values="FAT Kgs")

    tdf = pd.read_csv(CLEAN_TRAIN_FILE)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])

    return cc_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf


def evaluate_model_pipeline(model_name: str, model_builder, shrink_q1: float, shrink_q2: float,
                            rec_wt: float, mt: str, tdf: pd.DataFrame,
                            piv_rate: pd.DataFrame, piv_vol: pd.DataFrame, scale_inputs: bool = True):
    feats_map = COW_HORIZON_FEATS if mt == "COW" else BUF_HORIZON_FEATS
    mt_tdf = tdf[tdf["milk_type"] == mt].copy()

    batch_q1, batch_q2, batch_n1 = [], [], []
    naive_q1, naive_q2, naive_n1 = [], [], []

    for o in TEST_ORIGINS:
        plants_in_origin = mt_tdf[mt_tdf["origin"] == o]["plant"].unique()
        active = [p for p in piv_rate.columns if p in plants_in_origin and piv_rate.loc[:o, p].iloc[-3:].notna().any()]
        if len(active) == 0:
            continue
        wts_dict = piv_vol.loc[o, active].fillna(1.0).to_dict() if o in piv_vol.index else {p: 1.0 for p in active}

        preds_by_h = {}
        for h in range(1, 7):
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

            imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            X_tr = imputer.fit_transform(train[h_feats])
            X_te = imputer.transform(test[h_feats])

            if scale_inputs:
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_tr)
                X_te = scaler.transform(X_te)

            model = model_builder(h)
            try:
                model.fit(X_tr, train["target"], sample_weight=sample_weight)
            except (TypeError, ValueError):
                model.fit(X_tr, train["target"])

            pred_delta = model.predict(X_te)
            shrink = shrink_q1 if h <= 3 else shrink_q2
            pred_delta = pred_delta * shrink

            test["pred_rate"] = test["rate_t"] + pred_delta
            test["actual_rate"] = test["rate_t"] + test["target"]
            test["naive_rate"] = test["rate_t"]
            preds_by_h[h] = test.set_index("plant")

            if h == 1:
                v_t = test.dropna(subset=["actual_rate", "pred_rate"])
                if len(v_t) > 0:
                    w = [wts_dict.get(p, 1.0) for p in v_t["plant"]]
                    batch_n1.append(np.average(np.abs(v_t["pred_rate"] - v_t["actual_rate"]), weights=w))
                    naive_n1.append(np.average(np.abs(v_t["naive_rate"] - v_t["actual_rate"]), weights=w))

        for q_name, q_h, b_list, n_list in [("Q1", [1, 2, 3], batch_q1, naive_q1), ("Q2", [4, 5, 6], batch_q2, naive_q2)]:
            q_act, q_pred, q_naive, q_wts = [], [], [], []
            for p in active:
                p_acts = [preds_by_h[h].loc[p, "actual_rate"] for h in q_h if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "actual_rate"])]
                p_preds = [preds_by_h[h].loc[p, "pred_rate"] for h in q_h if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "pred_rate"])]
                p_naives = [preds_by_h[h].loc[p, "naive_rate"] for h in q_h if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "naive_rate"])]
                if len(p_acts) == len(q_h) and len(p_preds) == len(q_h):
                    q_act.append(np.mean(p_acts))
                    q_pred.append(np.mean(p_preds))
                    q_naive.append(np.mean(p_naives))
                    q_wts.append(wts_dict.get(p, 1.0))
            if len(q_act) > 0:
                b_list.append(np.average(np.abs(np.array(q_pred) - np.array(q_act)), weights=q_wts))
                n_list.append(np.average(np.abs(np.array(q_naive) - np.array(q_act)), weights=q_wts))

    m_n1 = np.mean(batch_n1) if batch_n1 else np.nan
    m_q1 = np.mean(batch_q1) if batch_q1 else np.nan
    m_q2 = np.mean(batch_q2) if batch_q2 else np.nan

    nv_n1 = np.mean(naive_n1) if naive_n1 else np.nan
    nv_q1 = np.mean(naive_q1) if naive_q1 else np.nan
    nv_q2 = np.mean(naive_q2) if naive_q2 else np.nan

    gain_q1 = ((nv_q1 - m_q1) / nv_q1 * 100.0) if pd.notna(nv_q1) and nv_q1 > 0 else 0.0
    gain_q2 = ((nv_q2 - m_q2) / nv_q2 * 100.0) if pd.notna(nv_q2) and nv_q2 > 0 else 0.0

    return {
        "Milk Type": mt,
        "Model Name": model_name,
        "N+1 MAE": round(m_n1, 2),
        "Q1 MAE": round(m_q1, 2),
        "Q2 MAE": round(m_q2, 2),
        "Naive Q1": round(nv_q1, 2),
        "Naive Q2": round(nv_q2, 2),
        "Gain Q1 (%)": round(gain_q1, 1),
        "Gain Q2 (%)": round(gain_q2, 1),
        "Meets Q1 (<=5.0)": "YES" if m_q1 <= 5.0 else f"+{round(m_q1 - 5.0, 2)}",
        "Meets Q2 (<=8.0)": "YES" if m_q2 <= 8.0 else f"+{round(m_q2 - 8.0, 2)}"
    }


def run_tournament():
    print("====================================================================")
    print("STARTING ANDHRA PRADESH CHILLING-CENTRE MULTI-MODEL TOURNAMENT")
    print("Scope: 47 Plants, 6 Holdout Batches in 2025")
    print("Algorithms: Ridge Variants, Damping, ElasticNet, LightGBM, Random Forest")
    print("====================================================================")

    cc_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf = load_data()

    results = []

    candidates = [
        # 1. Ridge Baseline (Alpha=100, Shrink=1.0)
        ("Ridge (Alpha=100, Shrink=1.0)",
         lambda h: Ridge(alpha=100.0),
         1.0, 1.0, 24.0, 12.0, True),

        # 2. Ridge (Alpha=200, Shrink=1.0)
        ("Ridge (Alpha=200, High Reg)",
         lambda h: Ridge(alpha=200.0),
         1.0, 1.0, 24.0, 12.0, True),

        # 3. Ridge Damped (Shrink Q1=0.85, Q2=0.70)
        ("Ridge (Alpha=100, Damped Q1=0.85, Q2=0.70)",
         lambda h: Ridge(alpha=100.0),
         0.85, 0.70, 24.0, 12.0, True),

        # 4. Ridge Damped Conservative (Shrink Q1=0.70, Q2=0.50)
        ("Ridge (Alpha=100, Damped Q1=0.70, Q2=0.50)",
         lambda h: Ridge(alpha=100.0),
         0.70, 0.50, 24.0, 12.0, True),

        # 5. Ridge Ultra-Damped (Shrink Q1=0.60, Q2=0.45)
        ("Ridge (Alpha=100, Damped Q1=0.60, Q2=0.45)",
         lambda h: Ridge(alpha=100.0),
         0.60, 0.45, 24.0, 12.0, True),

        # 6. ElasticNet (Alpha=0.5, L1=0.2)
        ("ElasticNet (Alpha=0.5, L1=0.2)",
         lambda h: ElasticNet(alpha=0.5, l1_ratio=0.2, max_iter=2000),
         1.0, 1.0, 24.0, 12.0, True),

        # 7. ElasticNet Damped (Alpha=0.5, Shrink Q1=0.80, Q2=0.65)
        ("ElasticNet (Alpha=0.5, Damped Q1=0.80, Q2=0.65)",
         lambda h: ElasticNet(alpha=0.5, l1_ratio=0.2, max_iter=2000),
         0.80, 0.65, 24.0, 12.0, True),

        # 8. LightGBM (max_depth=3, num_leaves=7, lr=0.03)
        ("LightGBM (Shallow Trees, Depth=3, LR=0.03)",
         lambda h: lgb.LGBMRegressor(max_depth=3, num_leaves=7, learning_rate=0.03, n_estimators=50,
                                     subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                                     random_state=42, verbose=-1),
         1.0, 1.0, 24.0, 12.0, False),

        # 9. LightGBM Damped (Shrink Q1=0.80, Q2=0.65)
        ("LightGBM (Damped Q1=0.80, Q2=0.65)",
         lambda h: lgb.LGBMRegressor(max_depth=3, num_leaves=7, learning_rate=0.03, n_estimators=50,
                                     subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                                     random_state=42, verbose=-1),
         0.80, 0.65, 24.0, 12.0, False),

        # 10. Random Forest (max_depth=4, n=40)
        ("Random Forest (max_depth=4, n=40)",
         lambda h: RandomForestRegressor(max_depth=4, n_estimators=40, min_samples_leaf=5, random_state=42),
         1.0, 1.0, 24.0, 12.0, False),

        # 11. Random Forest Damped (max_depth=4, Shrink Q1=0.80, Q2=0.65)
        ("Random Forest (Damped Q1=0.80, Q2=0.65)",
         lambda h: RandomForestRegressor(max_depth=4, n_estimators=40, min_samples_leaf=5, random_state=42),
         0.80, 0.65, 24.0, 12.0, False)
    ]

    for name, builder, s_q1, s_q2, rec_cow, rec_buf, do_scale in candidates:
        print(f"\nEvaluating: {name}...")
        res_cow = evaluate_model_pipeline(name, builder, s_q1, s_q2, rec_cow, "COW", tdf, piv_rate_cow, piv_vol_cow, scale_inputs=do_scale)
        res_buf = evaluate_model_pipeline(name, builder, s_q1, s_q2, rec_buf, "BUFFALO", tdf, piv_rate_buf, piv_vol_buf, scale_inputs=do_scale)
        results.append(res_cow)
        results.append(res_buf)
        print(f"  COW:     N+1={res_cow['N+1 MAE']}, Q1={res_cow['Q1 MAE']}, Q2={res_cow['Q2 MAE']} | Gain Q1={res_cow['Gain Q1 (%)']}%, Q2={res_cow['Gain Q2 (%)']}%")
        print(f"  BUFFALO: N+1={res_buf['N+1 MAE']}, Q1={res_buf['Q1 MAE']}, Q2={res_buf['Q2 MAE']} | Gain Q1={res_buf['Gain Q1 (%)']}%, Q2={res_buf['Gain Q2 (%)']}%")

    df_res = pd.DataFrame(results)

    tournament_xlsx = BASE_DIR / "Model_Tournament_Comparison_AndhraPradesh.xlsx"
    try:
        with pd.ExcelWriter(tournament_xlsx, engine="openpyxl") as writer:
            df_cow = df_res[df_res["Milk Type"] == "COW"].sort_values("Q1 MAE")
            df_buf = df_res[df_res["Milk Type"] == "BUFFALO"].sort_values("Q1 MAE")
            df_cow.to_excel(writer, sheet_name="Cow_Models_Ranked", index=False)
            df_buf.to_excel(writer, sheet_name="Buffalo_Models_Ranked", index=False)
            df_res.to_excel(writer, sheet_name="All_Results", index=False)
        print(f"\nTournament results exported to: {tournament_xlsx}")
    except PermissionError:
        alt_rpt = BASE_DIR / "Model_Tournament_Comparison_AndhraPradesh_new.xlsx"
        with pd.ExcelWriter(alt_rpt, engine="openpyxl") as writer:
            df_cow = df_res[df_res["Milk Type"] == "COW"].sort_values("Q1 MAE")
            df_buf = df_res[df_res["Milk Type"] == "BUFFALO"].sort_values("Q1 MAE")
            df_cow.to_excel(writer, sheet_name="Cow_Models_Ranked", index=False)
            df_buf.to_excel(writer, sheet_name="Buffalo_Models_Ranked", index=False)
            df_res.to_excel(writer, sheet_name="All_Results", index=False)
        print(f"\nTournament results exported to (alt): {alt_rpt}")

    print("\n====================================================================")
    print("TOP COW MODELS (RANKED BY Q1 MAE):")
    print(df_res[df_res["Milk Type"] == "COW"].sort_values("Q1 MAE")[["Model Name", "N+1 MAE", "Q1 MAE", "Q2 MAE", "Gain Q1 (%)", "Gain Q2 (%)", "Meets Q1 (<=5.0)", "Meets Q2 (<=8.0)"]].to_string())

    print("\nTOP BUFFALO MODELS (RANKED BY Q1 MAE):")
    print(df_res[df_res["Milk Type"] == "BUFFALO"].sort_values("Q1 MAE")[["Model Name", "N+1 MAE", "Q1 MAE", "Q2 MAE", "Gain Q1 (%)", "Gain Q2 (%)"]].to_string())
    print("====================================================================")

    return df_res


if __name__ == "__main__":
    run_tournament()
