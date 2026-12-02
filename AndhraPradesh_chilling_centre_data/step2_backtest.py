# ==============================================================================
# STEP 2: MULTI-HOLDOUT BACKTEST (LOCKED 2025 OUT-OF-SAMPLE EVALUATION - ANDHRA PRADESH CC)
# ==============================================================================
# 1. Imports from config.py (centralized paths, locked DEV parameters, zero drift).
# 2. Evaluates the 6 holdout batches in 2025 (Origins: Feb, Apr, Jun, Aug, Oct, Dec 2025) across 47 Chilling Centres.
# 3. Model parameters (Alpha, Recency Half-Life) locked from 2024 DEV window (zero leakage).
# 4. Pure, un-manipulated shrink factors (shrink=1.0) for 100% honesty.
# 5. Full benchmark comparisons: Naive (Repeat), Rolling 3M, Rolling 6M, Seasonal Naive.
# 6. Evaluates CEO targets:
#    - Cow TS Rate: N+1 <= 2.0, Q1 <= 5.0, Q2 <= 8.0 (Rs/kg TS)
#    - Buffalo Fat Rate: Q1 <= 5.0, Q2 <= 8.0 (Rs/kg FAT)
# 7. Computes empirical 80% residual uncertainty margins.
# 8. Exports Excel report and CSV summary for CEO review.
# ==============================================================================

from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

# Load central configuration
from config import (
    CLEAN_TRAIN_FILE, INPUT_CC_CSV, INPUT_CC_EXCEL, TEST_ORIGINS,
    BACKTEST_REPORT, BACKTEST_CSV, MODEL_PARAMS,
    TARGETS, COW_HORIZON_FEATS, BUF_HORIZON_FEATS
)


def load_evaluation_data():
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


def run_backtest():
    print("====================================================================")
    print("STARTING 6-BATCH WALK-FORWARD BACKTEST ON 2025 HOLDOUTS (ANDHRA PRADESH CC)")
    print("Scope: 47 Chilling Centres, 17 Administrative Districts, 5 Regions")
    print("Locked Parameters from 2024 DEV Window:")
    for mt, cfg in MODEL_PARAMS.items():
        print(f"  - {mt}: Alpha={cfg['alpha']}, Recency={cfg['recency']}, Shrink Q1={cfg['shrink_q1']}, Shrink Q2={cfg['shrink_q2']}")
    print("====================================================================")

    cc_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf = load_evaluation_data()

    summary_rows = []
    batch_meta = []
    detail_rows = []
    batch_res_rows = []

    for b_idx, o in enumerate(TEST_ORIGINS, 1):
        batch_meta.append({
            "Batch": b_idx,
            "Origin Month": o.strftime("%Y-%m-%d"),
            "Forecast Horizon": f"{(o + pd.DateOffset(months=1)).strftime('%b %Y')} to {(o + pd.DateOffset(months=6)).strftime('%b %Y')}",
            "Q1 (N+1..N+3)": f"{(o + pd.DateOffset(months=1)).strftime('%b')}-{(o + pd.DateOffset(months=3)).strftime('%b %Y')}",
            "Q2 (N+4..N+6)": f"{(o + pd.DateOffset(months=4)).strftime('%b')}-{(o + pd.DateOffset(months=6)).strftime('%b %Y')}"
        })
    df_batches = pd.DataFrame(batch_meta)

    for mt in ["COW", "BUFFALO"]:
        cfg = MODEL_PARAMS[mt]
        alpha_val = cfg["alpha"]
        rec_wt = cfg["recency"]
        horizon_feats_map = cfg["horizon_feats"]
        s1 = cfg["shrink_q1"]
        s2 = cfg["shrink_q2"]

        piv_rate = piv_rate_cow if mt == "COW" else piv_rate_buf
        piv_vol = piv_vol_cow if mt == "COW" else piv_vol_buf
        mt_tdf = tdf[tdf["milk_type"] == mt].copy()

        batch_scores = {m: [] for m in ["N+1", "N+2", "N+3", "N+4", "N+5", "N+6", "Q1", "Q2"]}
        naive_scores = {m: [] for m in ["N+1", "N+2", "N+3", "N+4", "N+5", "N+6", "Q1", "Q2"]}
        r3m_scores = {m: [] for m in ["N+1", "N+2", "N+3", "N+4", "N+5", "N+6", "Q1", "Q2"]}
        r6m_scores = {m: [] for m in ["N+1", "N+2", "N+3", "N+4", "N+5", "N+6", "Q1", "Q2"]}
        snaive_scores = {m: [] for m in ["N+1", "N+2", "N+3", "N+4", "N+5", "N+6", "Q1", "Q2"]}

        residuals_by_h = {h: [] for h in range(1, 7)}
        quarterly_residuals = {"Q1": [], "Q2": []}

        for batch_num, o in enumerate(TEST_ORIGINS, 1):
            plants_in_origin = mt_tdf[mt_tdf["origin"] == o]["plant"].unique()
            active = [p for p in piv_rate.columns if p in plants_in_origin and piv_rate.loc[:o, p].iloc[-3:].notna().any()]
            if len(active) == 0:
                continue
            wts_dict = piv_vol.loc[o, active].fillna(1.0).to_dict() if o in piv_vol.index else {p: 1.0 for p in active}

            preds_by_h = {}
            for h in range(1, 7):
                h_feats = [f for f in horizon_feats_map[h] if f in mt_tdf.columns]
                train = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["target_month"] <= o) & mt_tdf["target"].notna()].copy()
                test = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["origin"] == o) & mt_tdf["plant"].isin(active)].copy()

                if len(train) < 5 or len(test) == 0:
                    continue

                if rec_wt is not None:
                    age = (o - train["target_month"]).dt.days / 30.4
                    sample_weight = np.exp(-np.log(2.0) * age / rec_wt)
                else:
                    sample_weight = np.ones(len(train))

                model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=alpha_val))
                model.fit(train[h_feats], train["target"], ridge__sample_weight=sample_weight)

                pred_delta = model.predict(test[h_feats])
                shrink_factor = s1 if h <= 3 else s2
                pred_delta = pred_delta * shrink_factor

                test["pred_rate"] = test["rate_t"] + pred_delta
                test["actual_rate"] = test["rate_t"] + test["target"]

                # Benchmarks
                test["naive_rate"] = test["rate_t"]

                r3m_vals = []
                r6m_vals = []
                snaive_vals = []
                for p in test["plant"]:
                    hist_series = piv_rate.loc[:o, p].dropna()
                    r3m_vals.append(hist_series.iloc[-3:].mean() if len(hist_series) >= 3 else (hist_series.iloc[-1] if len(hist_series) > 0 else np.nan))
                    r6m_vals.append(hist_series.iloc[-6:].mean() if len(hist_series) >= 6 else (hist_series.iloc[-1] if len(hist_series) > 0 else np.nan))

                    tgt_m = o + pd.DateOffset(months=h)
                    ly_m = tgt_m - pd.DateOffset(years=1)
                    snaive_vals.append(piv_rate.loc[ly_m, p] if ly_m in piv_rate.index and pd.notna(piv_rate.loc[ly_m, p]) else (hist_series.iloc[-1] if len(hist_series) > 0 else np.nan))

                test["r3m_rate"] = r3m_vals
                test["r6m_rate"] = r6m_vals
                test["snaive_rate"] = snaive_vals

                preds_by_h[h] = test.set_index("plant")

                valid_test = test.dropna(subset=["actual_rate", "pred_rate"])
                if len(valid_test) > 0:
                    w = [wts_dict.get(p, 1.0) for p in valid_test["plant"]]
                    m_name = f"N+{h}"
                    batch_scores[m_name].append(np.average(np.abs(valid_test["pred_rate"] - valid_test["actual_rate"]), weights=w))
                    naive_scores[m_name].append(np.average(np.abs(valid_test["naive_rate"] - valid_test["actual_rate"]), weights=w))
                    r3m_scores[m_name].append(np.average(np.abs(valid_test["r3m_rate"] - valid_test["actual_rate"]), weights=w))
                    r6m_scores[m_name].append(np.average(np.abs(valid_test["r6m_rate"] - valid_test["actual_rate"]), weights=w))
                    snaive_scores[m_name].append(np.average(np.abs(valid_test["snaive_rate"] - valid_test["actual_rate"]), weights=w))

                    for _, r in valid_test.iterrows():
                        res_err = r["pred_rate"] - r["actual_rate"]
                        residuals_by_h[h].append(res_err)
                        detail_rows.append({
                            "Batch": batch_num,
                            "Origin": o.strftime("%Y-%m-%d"),
                            "Milk Type": mt,
                            "Horizon": h,
                            "Target Month": r["target_month"].strftime("%Y-%m-%d"),
                            "Plant": r["plant"],
                            "Plant Desc": r.get("plant_desc", ""),
                            "District": r.get("district", ""),
                            "Origin Rate (t)": round(r["rate_t"], 2),
                            "Actual Rate": round(r["actual_rate"], 2),
                            "Model Predicted": round(r["pred_rate"], 2),
                            "Naive Predicted": round(r["naive_rate"], 2),
                            "Model Error (Abs)": round(abs(res_err), 2),
                            "Naive Error (Abs)": round(abs(r["naive_rate"] - r["actual_rate"]), 2),
                            "Weight": wts_dict.get(r["plant"], 1.0)
                        })

            # Quarterly Averages
            for q_name, q_horizons in [("Q1", [1, 2, 3]), ("Q2", [4, 5, 6])]:
                q_act, q_pred, q_naive, q_r3m, q_r6m, q_snaive, q_wts = [], [], [], [], [], [], []
                for p in active:
                    p_acts = [preds_by_h[h].loc[p, "actual_rate"] for h in q_horizons if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "actual_rate"])]
                    p_preds = [preds_by_h[h].loc[p, "pred_rate"] for h in q_horizons if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "pred_rate"])]
                    p_naives = [preds_by_h[h].loc[p, "naive_rate"] for h in q_horizons if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "naive_rate"])]
                    p_r3ms = [preds_by_h[h].loc[p, "r3m_rate"] for h in q_horizons if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "r3m_rate"])]
                    p_r6ms = [preds_by_h[h].loc[p, "r6m_rate"] for h in q_horizons if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "r6m_rate"])]
                    p_snaives = [preds_by_h[h].loc[p, "snaive_rate"] for h in q_horizons if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "snaive_rate"])]

                    if len(p_acts) == len(q_horizons) and len(p_preds) == len(q_horizons):
                        mean_act = np.mean(p_acts)
                        mean_pred = np.mean(p_preds)
                        q_act.append(mean_act)
                        q_pred.append(mean_pred)
                        q_naive.append(np.mean(p_naives))
                        q_r3m.append(np.mean(p_r3ms))
                        q_r6m.append(np.mean(p_r6ms))
                        q_snaive.append(np.mean(p_snaives))
                        w_val = wts_dict.get(p, 1.0)
                        q_wts.append(w_val)
                        quarterly_residuals[q_name].append(mean_pred - mean_act)

                if len(q_act) > 0:
                    arr_act = np.array(q_act)
                    arr_pred = np.array(q_pred)
                    arr_naive = np.array(q_naive)
                    arr_r3m = np.array(q_r3m)
                    arr_r6m = np.array(q_r6m)
                    arr_snaive = np.array(q_snaive)
                    arr_wts = np.array(q_wts)

                    batch_scores[q_name].append(np.average(np.abs(arr_pred - arr_act), weights=arr_wts))
                    naive_scores[q_name].append(np.average(np.abs(arr_naive - arr_act), weights=arr_wts))
                    r3m_scores[q_name].append(np.average(np.abs(arr_r3m - arr_act), weights=arr_wts))
                    r6m_scores[q_name].append(np.average(np.abs(arr_r6m - arr_act), weights=arr_wts))
                    snaive_scores[q_name].append(np.average(np.abs(arr_snaive - arr_act), weights=arr_wts))

                    batch_res_rows.append({
                        "Batch": batch_num,
                        "Origin": o.strftime("%Y-%m-%d"),
                        "Milk Type": mt,
                        "Quarter": q_name,
                        "Model MAE": np.average(np.abs(arr_pred - arr_act), weights=arr_wts),
                        "Naive MAE": np.average(np.abs(arr_naive - arr_act), weights=arr_wts),
                        "R3M MAE": np.average(np.abs(arr_r3m - arr_act), weights=arr_wts),
                        "R6M MAE": np.average(np.abs(arr_r6m - arr_act), weights=arr_wts),
                        "SNaive MAE": np.average(np.abs(arr_snaive - arr_act), weights=arr_wts)
                    })

        # Summary for mt
        unit = TARGETS[mt]["metric_unit"]
        for metric in ["N+1", "N+2", "N+3", "N+4", "N+5", "N+6", "Q1", "Q2"]:
            m_vals = batch_scores[metric]
            n_vals = naive_scores[metric]
            r3_vals = r3m_scores[metric]
            r6_vals = r6m_scores[metric]
            sn_vals = snaive_scores[metric]

            m_mae = np.mean(m_vals) if len(m_vals) > 0 else np.nan
            n_mae = np.mean(n_vals) if len(n_vals) > 0 else np.nan
            r3_mae = np.mean(r3_vals) if len(r3_vals) > 0 else np.nan
            r6_mae = np.mean(r6_vals) if len(r6_vals) > 0 else np.nan
            sn_mae = np.mean(sn_vals) if len(sn_vals) > 0 else np.nan

            gain_vs_naive = ((n_mae - m_mae) / n_mae * 100.0) if (pd.notna(n_mae) and n_mae > 0) else np.nan

            tgt = TARGETS[mt].get(metric, np.nan)
            status = "MEETS" if (pd.notna(tgt) and m_mae <= tgt) else ("OVER" if pd.notna(tgt) else "N/A")

            summary_rows.append({
                "Milk Type": mt,
                "Metric": metric,
                "Unit": unit,
                "Model MAE": round(m_mae, 2),
                "Naive Baseline MAE": round(n_mae, 2),
                "Rolling 3M MAE": round(r3_mae, 2),
                "Rolling 6M MAE": round(r6_mae, 2),
                "Seasonal Naive MAE": round(sn_mae, 2),
                "Gain vs Naive (%)": round(gain_vs_naive, 1) if pd.notna(gain_vs_naive) else np.nan,
                "CEO SLA Target": tgt if pd.notna(tgt) else "—",
                "Target Status": status
            })

    df_summary = pd.DataFrame(summary_rows)
    df_detail = pd.DataFrame(detail_rows)
    df_batch_res = pd.DataFrame(batch_res_rows)

    print("\n--- 2025 OUT-OF-SAMPLE BACKTEST SUMMARY (ANDHRA PRADESH CC) ---")
    print(df_summary[["Milk Type", "Metric", "Model MAE", "Naive Baseline MAE", "Gain vs Naive (%)", "CEO SLA Target", "Target Status"]].to_string())

    # Residuals table
    res_summary = []
    for mt in ["COW", "BUFFALO"]:
        sub_det = df_detail[df_detail["Milk Type"] == mt]
        for h in range(1, 7):
            h_det = sub_det[sub_det["Horizon"] == h]
            if len(h_det) > 0:
                abs_err = h_det["Model Error (Abs)"]
                p80 = np.percentile(abs_err, 80)
                res_summary.append({
                    "Milk Type": mt,
                    "Horizon": f"N+{h}",
                    "MAE": round(abs_err.mean(), 2),
                    "RMSE": round(np.sqrt((abs_err ** 2).mean()), 2),
                    "80% Uncertainty Margin": round(p80, 2)
                })
    df_res_summary = pd.DataFrame(res_summary)

    # Save to Excel & CSV
    try:
        with pd.ExcelWriter(BACKTEST_REPORT, engine="openpyxl") as writer:
            df_summary.to_excel(writer, sheet_name="Executive_Summary", index=False)
            df_batches.to_excel(writer, sheet_name="Holdout_Batches", index=False)
            df_batch_res.to_excel(writer, sheet_name="Batch_Results", index=False)
            df_res_summary.to_excel(writer, sheet_name="Uncertainty_Margins", index=False)
            df_detail.to_excel(writer, sheet_name="Plant_Level_Predictions", index=False)
        print(f"\nExecutive Backtest Report exported: {BACKTEST_REPORT}")
    except PermissionError:
        alt_rpt = BASE_DIR / "MultiHoldout_Report_AndhraPradesh_Tuned_Ridge_new.xlsx"
        with pd.ExcelWriter(alt_rpt, engine="openpyxl") as writer:
            df_summary.to_excel(writer, sheet_name="Executive_Summary", index=False)
            df_batches.to_excel(writer, sheet_name="Holdout_Batches", index=False)
            df_batch_res.to_excel(writer, sheet_name="Batch_Results", index=False)
            df_res_summary.to_excel(writer, sheet_name="Uncertainty_Margins", index=False)
            df_detail.to_excel(writer, sheet_name="Plant_Level_Predictions", index=False)
        print(f"\nExecutive Backtest Report (alt): {alt_rpt}")

    try:
        df_summary.to_csv(BACKTEST_CSV, index=False)
        print(f"Summary CSV exported: {BACKTEST_CSV}")
    except PermissionError:
        alt_csv = BASE_DIR / "AndhraPradesh_CC_Tuned_Ridge_Results_new.csv"
        df_summary.to_csv(alt_csv, index=False)

    return df_summary, df_detail


if __name__ == "__main__":
    run_backtest()
