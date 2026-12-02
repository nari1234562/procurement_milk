# ==============================================================================
# STEP 2: MULTI-HOLDOUT BACKTEST (LOCKED 2025 EVALUATION - ANDHRA PRADESH DISTRICT)
# ==============================================================================
# 1. Imports from config.py (centralized paths, locked parameters, zero leakage).
# 2. Evaluates the 6 holdout batches in 2025 across all 17 Administrative Districts.
# 3. Model parameters (Alpha, Recency Half-Life) locked from DEV window.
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
    CLEAN_TRAIN_FILE, INPUT_DIST_CSV, INPUT_DIST_EXCEL, TEST_ORIGINS,
    BACKTEST_REPORT, BACKTEST_CSV, MODEL_PARAMS,
    TARGETS, COW_HORIZON_FEATS, BUF_HORIZON_FEATS
)


def load_evaluation_data():
    if INPUT_DIST_CSV and INPUT_DIST_CSV.exists():
        dist_df = pd.read_csv(INPUT_DIST_CSV)
    else:
        dist_df = pd.read_excel(INPUT_DIST_EXCEL)

    dist_df["Month"] = pd.to_datetime(dist_df["Month"])

    piv_rate_cow = dist_df.pivot(index="Month", columns="District", values="Rate_Cow")
    piv_rate_buf = dist_df.pivot(index="Month", columns="District", values="Rate_Buf")
    vol_c_col = "Cow_TS_Kgs" if "Cow_TS_Kgs" in dist_df.columns else "TS Kgs"
    vol_b_col = "Buf_FAT_Kgs" if "Buf_FAT_Kgs" in dist_df.columns else "FAT Kgs"
    piv_vol_cow = dist_df.pivot(index="Month", columns="District", values=vol_c_col)
    piv_vol_buf = dist_df.pivot(index="Month", columns="District", values=vol_b_col)

    tdf = pd.read_csv(CLEAN_TRAIN_FILE)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])

    return dist_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf


def run_backtest():
    print("====================================================================")
    print("STARTING 6-BATCH WALK-FORWARD BACKTEST ON 2025 HOLDOUTS (ANDHRA PRADESH DISTRICT)")
    print("Scope: 17 Administrative Districts, 5 Regions")
    print("Locked Parameters:")
    for mt, cfg in MODEL_PARAMS.items():
        print(f"  - {mt}: Alpha={cfg['alpha']}, Recency={cfg['recency']}, Shrink Q1={cfg['shrink_q1']}, Shrink Q2={cfg['shrink_q2']}")
    print("====================================================================")

    dist_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf = load_evaluation_data()

    summary_rows = []
    batch_meta = []
    detail_rows = []
    batch_res_rows = []
    unc_rows = []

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
        alpha_q2 = cfg.get("alpha_q2", alpha_val)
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
            districts_in_origin = mt_tdf[mt_tdf["origin"] == o]["district"].unique()
            active = [d for d in piv_rate.columns if d in districts_in_origin and piv_rate.loc[:o, d].iloc[-3:].notna().any()]
            if len(active) == 0:
                continue
            wts_dict = piv_vol.loc[o, active].fillna(1.0).to_dict() if o in piv_vol.index else {d: 1.0 for d in active}

            preds_by_h = {}
            for h in range(1, 7):
                h_feats = [f for f in horizon_feats_map[h] if f in mt_tdf.columns]
                train = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["target_month"] <= o) & mt_tdf["target"].notna()].copy()
                test = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["origin"] == o) & mt_tdf["district"].isin(active)].copy()

                if len(train) < 5 or len(test) == 0:
                    continue

                if rec_wt is not None:
                    age = (o - train["target_month"]).dt.days / 30.4
                    sample_weight = np.exp(-np.log(2.0) * age / rec_wt)
                else:
                    sample_weight = np.ones(len(train))

                h_alpha = alpha_val if h <= 3 else alpha_q2
                model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=h_alpha))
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
                for d in test["district"]:
                    hist_series = piv_rate.loc[:o, d].dropna()
                    r3m_vals.append(hist_series.iloc[-3:].mean() if len(hist_series) >= 3 else (hist_series.iloc[-1] if len(hist_series) > 0 else np.nan))
                    r6m_vals.append(hist_series.iloc[-6:].mean() if len(hist_series) >= 6 else (hist_series.iloc[-1] if len(hist_series) > 0 else np.nan))

                    tgt_m = o + pd.DateOffset(months=h)
                    ly_m = tgt_m - pd.DateOffset(years=1)
                    snaive_vals.append(piv_rate.loc[ly_m, d] if ly_m in piv_rate.index and pd.notna(piv_rate.loc[ly_m, d]) else (hist_series.iloc[-1] if len(hist_series) > 0 else np.nan))

                test["r3m_rate"] = r3m_vals
                test["r6m_rate"] = r6m_vals
                test["snaive_rate"] = snaive_vals

                preds_by_h[h] = test.set_index("district")

                valid_test = test.dropna(subset=["actual_rate", "pred_rate"])
                if len(valid_test) > 0:
                    w = [wts_dict.get(d, 1.0) for d in valid_test["district"]]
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
                            "District": r["district"],
                            "Region": r.get("region", ""),
                            "Origin Rate (t)": round(r["rate_t"], 2),
                            "Actual Rate": round(r["actual_rate"], 2),
                            "Predicted Rate": round(r["pred_rate"], 2),
                            "Error (Pred - Act)": round(res_err, 2),
                            "Absolute Error": round(abs(res_err), 2),
                            "Naive Rate": round(r["naive_rate"], 2),
                            "Volume Weight": round(wts_dict.get(r["district"], 1.0), 1)
                        })

            # Batch Q1 and Q2
            q1_act, q1_pred, q1_naive, q1_r3m, q1_r6m, q1_snaive, q1_wts = [], [], [], [], [], [], []
            q2_act, q2_pred, q2_naive, q2_r3m, q2_r6m, q2_snaive, q2_wts = [], [], [], [], [], [], []

            for d in active:
                # Q1: 1..3
                acts_q1 = [preds_by_h[h].loc[d, "actual_rate"] for h in [1, 2, 3] if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "actual_rate"])]
                preds_q1 = [preds_by_h[h].loc[d, "pred_rate"] for h in [1, 2, 3] if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "pred_rate"])]
                naives_q1 = [preds_by_h[h].loc[d, "naive_rate"] for h in [1, 2, 3] if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "naive_rate"])]
                r3m_q1 = [preds_by_h[h].loc[d, "r3m_rate"] for h in [1, 2, 3] if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "r3m_rate"])]
                r6m_q1 = [preds_by_h[h].loc[d, "r6m_rate"] for h in [1, 2, 3] if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "r6m_rate"])]
                snaive_q1 = [preds_by_h[h].loc[d, "snaive_rate"] for h in [1, 2, 3] if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "snaive_rate"])]

                if len(acts_q1) == 3 and len(preds_q1) == 3:
                    q1_act.append(np.mean(acts_q1))
                    q1_pred.append(np.mean(preds_q1))
                    q1_naive.append(np.mean(naives_q1))
                    q1_r3m.append(np.mean(r3m_q1))
                    q1_r6m.append(np.mean(r6m_q1))
                    q1_snaive.append(np.mean(snaive_q1))
                    q1_wts.append(wts_dict.get(d, 1.0))
                    quarterly_residuals["Q1"].append(np.mean(preds_q1) - np.mean(acts_q1))

                # Q2: 4..6
                acts_q2 = [preds_by_h[h].loc[d, "actual_rate"] for h in [4, 5, 6] if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "actual_rate"])]
                preds_q2 = [preds_by_h[h].loc[d, "pred_rate"] for h in [4, 5, 6] if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "pred_rate"])]
                naives_q2 = [preds_by_h[h].loc[d, "naive_rate"] for h in [4, 5, 6] if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "naive_rate"])]
                r3m_q2 = [preds_by_h[h].loc[d, "r3m_rate"] for h in [4, 5, 6] if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "r3m_rate"])]
                r6m_q2 = [preds_by_h[h].loc[d, "r6m_rate"] for h in [4, 5, 6] if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "r6m_rate"])]
                snaive_q2 = [preds_by_h[h].loc[d, "snaive_rate"] for h in [4, 5, 6] if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "snaive_rate"])]

                if len(acts_q2) == 3 and len(preds_q2) == 3:
                    q2_act.append(np.mean(acts_q2))
                    q2_pred.append(np.mean(preds_q2))
                    q2_naive.append(np.mean(naives_q2))
                    q2_r3m.append(np.mean(r3m_q2))
                    q2_r6m.append(np.mean(r6m_q2))
                    q2_snaive.append(np.mean(snaive_q2))
                    q2_wts.append(wts_dict.get(d, 1.0))
                    quarterly_residuals["Q2"].append(np.mean(preds_q2) - np.mean(acts_q2))

            if len(q1_act) > 0:
                b_q1_mae = np.average(np.abs(np.array(q1_pred) - np.array(q1_act)), weights=q1_wts)
                batch_scores["Q1"].append(b_q1_mae)
                naive_scores["Q1"].append(np.average(np.abs(np.array(q1_naive) - np.array(q1_act)), weights=q1_wts))
                r3m_scores["Q1"].append(np.average(np.abs(np.array(q1_r3m) - np.array(q1_act)), weights=q1_wts))
                r6m_scores["Q1"].append(np.average(np.abs(np.array(q1_r6m) - np.array(q1_act)), weights=q1_wts))
                snaive_scores["Q1"].append(np.average(np.abs(np.array(q1_snaive) - np.array(q1_act)), weights=q1_wts))

            if len(q2_act) > 0:
                b_q2_mae = np.average(np.abs(np.array(q2_pred) - np.array(q2_act)), weights=q2_wts)
                batch_scores["Q2"].append(b_q2_mae)
                naive_scores["Q2"].append(np.average(np.abs(np.array(q2_naive) - np.array(q2_act)), weights=q2_wts))
                r3m_scores["Q2"].append(np.average(np.abs(np.array(q2_r3m) - np.array(q2_act)), weights=q2_wts))
                r6m_scores["Q2"].append(np.average(np.abs(np.array(q2_r6m) - np.array(q2_act)), weights=q2_wts))
                snaive_scores["Q2"].append(np.average(np.abs(np.array(q2_snaive) - np.array(q2_act)), weights=q2_wts))

            batch_res_rows.append({
                "Batch": batch_num,
                "Origin": o.strftime("%Y-%m-%d"),
                "Milk Type": mt,
                "Model Q1 MAE": round(b_q1_mae, 2) if len(q1_act) > 0 else np.nan,
                "Naive Q1 MAE": round(naive_scores["Q1"][-1], 2) if len(q1_act) > 0 else np.nan,
                "Model Q2 MAE": round(b_q2_mae, 2) if len(q2_act) > 0 else np.nan,
                "Naive Q2 MAE": round(naive_scores["Q2"][-1], 2) if len(q2_act) > 0 else np.nan,
            })

        for m in ["N+1", "N+2", "N+3", "N+4", "N+5", "N+6", "Q1", "Q2"]:
            m_mae = np.mean(batch_scores[m]) if len(batch_scores[m]) > 0 else np.nan
            n_mae = np.mean(naive_scores[m]) if len(naive_scores[m]) > 0 else np.nan
            gain = ((n_mae - m_mae) / n_mae * 100.0) if (pd.notna(n_mae) and n_mae > 0) else 0.0

            tgt = TARGETS[mt].get(m, np.nan)
            status = "MEETS" if pd.notna(tgt) and m_mae <= tgt else ("OVER" if pd.notna(tgt) else "N/A")

            summary_rows.append({
                "Milk Type": mt,
                "Metric": m,
                "Model MAE": round(m_mae, 2),
                "Naive Baseline MAE": round(n_mae, 2),
                "Gain vs Naive (%)": round(gain, 1),
                "CEO SLA Target": tgt if pd.notna(tgt) else "—",
                "Target Status": status
            })

        for h in range(1, 7):
            res_list = residuals_by_h[h]
            p80 = float(np.percentile(np.abs(res_list), 80)) if len(res_list) > 0 else 0.0
            unc_rows.append({
                "Milk Type": mt,
                "Horizon": h,
                "Metric Name": f"N+{h}",
                "80% Uncertainty Margin": round(p80, 2),
                "Sample Size": len(res_list)
            })

    # Summary rows & uncertainty
    df_summary = pd.DataFrame(summary_rows)
    df_details = pd.DataFrame(detail_rows)
    df_batch_res = pd.DataFrame(batch_res_rows)
    df_unc = pd.DataFrame(unc_rows)

    print("\n--- 2025 OUT-OF-SAMPLE BACKTEST SUMMARY (ANDHRA PRADESH DISTRICT) ---")
    print(df_summary.to_string())

    # Export Report
    with pd.ExcelWriter(BACKTEST_REPORT, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Executive_Summary", index=False)
        df_batches.to_excel(writer, sheet_name="Holdout_Batches", index=False)
        df_batch_res.to_excel(writer, sheet_name="Batch_Results", index=False)
        df_unc.to_excel(writer, sheet_name="Uncertainty_Margins", index=False)
        df_details.head(1000).to_excel(writer, sheet_name="District_Predictions_Sample", index=False)

    df_summary.to_csv(BACKTEST_CSV, index=False)
    print(f"\nExecutive Backtest Report exported: {BACKTEST_REPORT}")
    print(f"Summary CSV exported: {BACKTEST_CSV}")


if __name__ == "__main__":
    run_backtest()
