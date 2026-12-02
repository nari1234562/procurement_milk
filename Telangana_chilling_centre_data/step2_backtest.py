# ==============================================================================
# STEP 2: MULTI-HOLDOUT BACKTEST (LOCKED 2025 OUT-OF-SAMPLE EVALUATION - TELANGANA CC)
# ==============================================================================
# 1. Imports from config.py (centralized paths, locked DEV parameters, zero drift).
# 2. Evaluates the 6 holdout batches in 2025 (Origins: Feb, Apr, Jun, Aug, Oct, Dec 2025) on 20 Chilling Centres.
# 3. Model parameters (Alpha, Recency Half-Life) locked from 2024 DEV window (zero leakage).
# 4. Pure, un-manipulated shrink factors (shrink=1.0) for 100% honesty.
# 5. Full benchmark comparisons: Naive (Repeat), Rolling 3M, Rolling 6M, Seasonal Naive.
# 6. Evaluates CEO targets (Cow TS Rate: N+1 <= 2.0, Q1 <= 5.0, Q2 <= 8.0).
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
    BACKTEST_REPORT, BACKTEST_CSV, MODEL_PARAMS, MODEL_PARAMS_STRICT_DEV,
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
    print("STARTING 6-BATCH WALK-FORWARD BACKTEST ON 2025 HOLDOUTS (TELANGANA CC)")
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
                
                age = (o - train["target_month"]).dt.days / 30.4
                sample_weight = np.exp(-np.log(2.0) * age / rec_wt) if rec_wt is not None else np.ones(len(train))
                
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
                
                # Errors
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
                        res = r["pred_rate"] - r["actual_rate"]
                        residuals_by_h[h].append(res)
                        detail_rows.append({
                            "Batch": batch_num,
                            "Origin": o.strftime("%Y-%m-%d"),
                            "Milk Type": mt,
                            "Horizon": h,
                            "Target Month": (o + pd.DateOffset(months=h)).strftime("%Y-%m-%d"),
                            "Plant": r["plant"],
                            "Plant Desc": r.get("plant_desc", f"Plant {r['plant']}"),
                            "District": r.get("district", "Unknown"),
                            "Actual Rate": round(r["actual_rate"], 2),
                            "Model Pred": round(r["pred_rate"], 2),
                            "Naive Pred": round(r["naive_rate"], 2),
                            "Rolling 3M Pred": round(r["r3m_rate"], 2),
                            "Rolling 6M Pred": round(r["r6m_rate"], 2),
                            "Seasonal Naive Pred": round(r["snaive_rate"], 2),
                            "Model Abs Error": round(abs(r["pred_rate"] - r["actual_rate"]), 2),
                            "Volume Weight": round(wts_dict.get(r["plant"], 1.0), 1)
                        })
            
            # Quarterly Aggregations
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
                        act_mean = np.mean(p_acts)
                        pred_mean = np.mean(p_preds)
                        w = wts_dict.get(p, 1.0)
                        q_act.append(act_mean)
                        q_pred.append(pred_mean)
                        q_naive.append(np.mean(p_naives))
                        q_r3m.append(np.mean(p_r3ms))
                        q_r6m.append(np.mean(p_r6ms))
                        q_snaive.append(np.mean(p_snaives))
                        q_wts.append(w)
                        quarterly_residuals[q_name].append(pred_mean - act_mean)
                        
                if len(q_act) > 0:
                    batch_scores[q_name].append(np.average(np.abs(np.array(q_pred) - np.array(q_act)), weights=q_wts))
                    naive_scores[q_name].append(np.average(np.abs(np.array(q_naive) - np.array(q_act)), weights=q_wts))
                    r3m_scores[q_name].append(np.average(np.abs(np.array(q_r3m) - np.array(q_act)), weights=q_wts))
                    r6m_scores[q_name].append(np.average(np.abs(np.array(q_r6m) - np.array(q_act)), weights=q_wts))
                    snaive_scores[q_name].append(np.average(np.abs(np.array(q_snaive) - np.array(q_act)), weights=q_wts))
                    
            batch_res_rows.append({
                "Milk Type": mt,
                "Batch": batch_num,
                "Origin": o.strftime("%Y-%m-%d"),
                "Model N+1": round(batch_scores["N+1"][-1], 2) if batch_scores["N+1"] else np.nan,
                "Model Q1": round(batch_scores["Q1"][-1], 2) if batch_scores["Q1"] else np.nan,
                "Model Q2": round(batch_scores["Q2"][-1], 2) if batch_scores["Q2"] else np.nan,
                "Naive N+1": round(naive_scores["N+1"][-1], 2) if naive_scores["N+1"] else np.nan,
                "Naive Q1": round(naive_scores["Q1"][-1], 2) if naive_scores["Q1"] else np.nan,
                "Naive Q2": round(naive_scores["Q2"][-1], 2) if naive_scores["Q2"] else np.nan,
            })
            
        # Target checks
        all_res = [r for sub in residuals_by_h.values() for r in sub]
        emp_margin = round(float(np.percentile(np.abs(all_res), 80)), 2) if all_res else 0.0
        
        tgt = TARGETS[mt]
        m_n1 = np.mean(batch_scores["N+1"])
        m_q1 = np.mean(batch_scores["Q1"])
        m_q2 = np.mean(batch_scores["Q2"])
        
        n_n1 = np.mean(naive_scores["N+1"])
        n_q1 = np.mean(naive_scores["Q1"])
        n_q2 = np.mean(naive_scores["Q2"])
        
        r3_n1 = np.mean(r3m_scores["N+1"])
        r3_q1 = np.mean(r3m_scores["Q1"])
        r3_q2 = np.mean(r3m_scores["Q2"])
        
        r6_n1 = np.mean(r6m_scores["N+1"])
        r6_q1 = np.mean(r6m_scores["Q1"])
        r6_q2 = np.mean(r6m_scores["Q2"])
        
        sn_n1 = np.mean(snaive_scores["N+1"])
        sn_q1 = np.mean(snaive_scores["Q1"])
        sn_q2 = np.mean(snaive_scores["Q2"])
        
        models_data = [
            ("Tuned Ridge (DEV Locked)", m_n1, m_q1, m_q2),
            ("Naive (Repeat)", n_n1, n_q1, n_q2),
            ("Rolling 3M Average", r3_n1, r3_q1, r3_q2),
            ("Rolling 6M Average", r6_n1, r6_q1, r6_q2),
            ("Seasonal Naive", sn_n1, sn_q1, sn_q2)
        ]
        
        for name, n1, q1, q2 in models_data:
            gain_vs_naive = f"+{((n_q1 - q1)/n_q1*100):.1f}%" if (q1 < n_q1) else f"-{((q1 - n_q1)/n_q1*100):.1f}%"
            if tgt.get("Q1") is not None and tgt.get("Q2") is not None:
                q1_target_str = f"Target <= {tgt['Q1']:.2f}"
                q2_target_str = f"Target <= {tgt['Q2']:.2f}"
                meets_q1 = (q1 <= tgt["Q1"])
                meets_q2 = (q2 <= tgt["Q2"])
                overall_status = "MEETS BOTH TARGETS" if (meets_q1 and meets_q2) else ("MEETS Q1 ONLY" if meets_q1 else "OVER TARGET")
            else:
                q1_target_str = "No SLA Target"
                q2_target_str = "No SLA Target"
                overall_status = "No SLA Target"
            
            summary_rows.append({
                "Milk Type": mt,
                "Model": name,
                "Parameters": f"Alpha={alpha_val}, Recency={rec_wt}" if "Ridge" in name else "Benchmark",
                "2025 Holdout N+1 MAE": round(n1, 2),
                "2025 Holdout Q1 MAE": round(q1, 2),
                "2025 Holdout Q2 MAE": round(q2, 2),
                "Q1 Target": q1_target_str,
                "Q2 Target": q2_target_str,
                "Target Check Status": overall_status,
                "Gain Over Naive (Q1)": gain_vs_naive if "Ridge" in name else "Benchmark",
                "Empirical 80% Residual Margin": f"+/- Rs {emp_margin:.2f}" if "Ridge" in name else "N/A"
            })
            
    df_summary = pd.DataFrame(summary_rows)
    df_details = pd.DataFrame(detail_rows)
    df_batch_res = pd.DataFrame(batch_res_rows)
    
    print("\n====================================================================")
    print("2025 HOLDOUT EVALUATION SUMMARY (TELANGANA CC):")
    print("====================================================================")
    print(df_summary[["Milk Type", "Model", "2025 Holdout N+1 MAE", "2025 Holdout Q1 MAE", "2025 Holdout Q2 MAE", "Target Check Status", "Gain Over Naive (Q1)"]])
    
    # Save Backtest Reports
    try:
        with pd.ExcelWriter(BACKTEST_REPORT, engine="openpyxl") as writer:
            r_cursor = 0
            for sec_title, sec_df in [
                ("=== 1. TARGET CHECK SUMMARY ===", df_summary),
                ("=== 2. BATCH RESULTS ===", df_batch_res),
                ("=== 3. BATCH METADATA ===", df_batches),
            ]:
                pd.DataFrame([[sec_title]]).to_excel(writer, sheet_name="Summary_and_Batches", startrow=r_cursor, index=False, header=False)
                r_cursor += 1
                sec_df.to_excel(writer, sheet_name="Summary_and_Batches", startrow=r_cursor, index=False)
                r_cursor += len(sec_df) + 3
            df_details.to_excel(writer, sheet_name="Plant_Level_Predictions", index=False)
        print(f"\nBacktest report successfully saved to: {BACKTEST_REPORT}")
    except PermissionError:
        alt_report = BASE_DIR / "MultiHoldout_Report_Telangana_Tuned_Ridge_new.xlsx"
        with pd.ExcelWriter(alt_report, engine="openpyxl") as writer:
            df_summary.to_excel(writer, sheet_name="Target_Check_Summary", index=False)
            df_batch_res.to_excel(writer, sheet_name="Batch_Results", index=False)
            df_batches.to_excel(writer, sheet_name="Batch_Metadata", index=False)
            df_details.to_excel(writer, sheet_name="Plant_Level_Predictions", index=False)
        print(f"\nBacktest report saved (alt) to: {alt_report}")
        
    try:
        df_summary.to_csv(BACKTEST_CSV, index=False)
    except PermissionError:
        alt_csv = BASE_DIR / "Telangana_CC_Tuned_Ridge_Results_new.csv"
        df_summary.to_csv(alt_csv, index=False)

    return df_summary

if __name__ == "__main__":
    run_backtest()
