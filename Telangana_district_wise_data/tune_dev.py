# ==============================================================================
# TUNE_DEV.PY - 2024 DEV-WINDOW HYPERPARAMETER SELECTION (TELANGANA DISTRICT)
# ==============================================================================
# Evaluates Alpha and Recency Half-Life on 2024 historical DEV origins ONLY.
# Uses district volume weighting (TS Kgs for Cow, FAT Kgs for Buffalo) across 14 Districts.
# Finds the optimal zero-leakage parameters on DEV window (2024) and exports report.
# ==============================================================================

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from config import (
    CLEAN_TRAIN_FILE, INPUT_DISTRICT_CSV, INPUT_DISTRICT_EXCEL,
    DEV_ORIGINS, DEV_TUNING_REPORT, COW_HORIZON_FEATS, BUF_HORIZON_FEATS, TARGETS
)

def load_district_pivots():
    if INPUT_DISTRICT_CSV and INPUT_DISTRICT_CSV.exists():
        dist_df = pd.read_csv(INPUT_DISTRICT_CSV)
    else:
        dist_df = pd.read_excel(INPUT_DISTRICT_EXCEL)
        
    dist_df["Month"] = pd.to_datetime(dist_df["Month"])
    
    piv_rate_cow = dist_df.pivot(index="Month", columns="District", values="Rate_Cow")
    piv_rate_buf = dist_df.pivot(index="Month", columns="District", values="Rate_Buf")
    piv_vol_cow = dist_df.pivot(index="Month", columns="District", values="TS Kgs")
    piv_vol_buf = dist_df.pivot(index="Month", columns="District", values="FAT Kgs")
    
    tdf = pd.read_csv(CLEAN_TRAIN_FILE)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])
    
    return dist_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf

def evaluate_district_dev_grid(tdf: pd.DataFrame, piv_rate: pd.DataFrame, piv_vol: pd.DataFrame,
                              mt: str, alpha_grid: list, recency_grid: list):
    mt_tdf = tdf[tdf["milk_type"] == mt].copy()
    base_feats_map = COW_HORIZON_FEATS if mt == "COW" else BUF_HORIZON_FEATS
    
    grid_results = []
    
    for alpha_val in alpha_grid:
        for rec_wt in recency_grid:
            batch_q1, batch_q2, batch_n1 = [], [], []
            
            for o in DEV_ORIGINS:
                if o not in piv_rate.index:
                    continue
                
                districts_in_origin = mt_tdf[mt_tdf["origin"] == o]["district"].unique()
                active = [d for d in piv_rate.columns if d in districts_in_origin and piv_rate.loc[:o, d].iloc[-3:].notna().any()]
                if len(active) == 0:
                    continue
                wts_dict = piv_vol.loc[o, active].fillna(1.0).to_dict() if o in piv_vol.index else {d: 1.0 for d in active}
                
                preds_by_h = {}
                for h in range(1, 7):
                    h_feats = [f for f in base_feats_map[h] if f in mt_tdf.columns]
                    
                    train = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["target_month"] <= o) & mt_tdf["target"].notna()].copy()
                    test = mt_tdf[(mt_tdf["horizon"] == h) & (mt_tdf["origin"] == o) & mt_tdf["district"].isin(active)].copy()
                    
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
                    test["pred_rate"] = test["rate_t"] + pred_delta
                    test["actual_rate"] = test["rate_t"] + test["target"]
                    preds_by_h[h] = test.set_index("district")
                    
                    if h == 1:
                        valid_test = test.dropna(subset=["actual_rate", "pred_rate"])
                        if len(valid_test) > 0:
                            w = [wts_dict.get(d, 1.0) for d in valid_test["district"]]
                            batch_n1.append(np.average(np.abs(valid_test["pred_rate"] - valid_test["actual_rate"]), weights=w))
                
                # Quarterly Averages
                for q_name, q_horizons, b_list in [("Q1", [1, 2, 3], batch_q1), ("Q2", [4, 5, 6], batch_q2)]:
                    q_act, q_pred, q_wts = [], [], []
                    for d in active:
                        d_acts = [preds_by_h[h].loc[d, "actual_rate"] for h in q_horizons if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "actual_rate"])]
                        d_preds = [preds_by_h[h].loc[d, "pred_rate"] for h in q_horizons if h in preds_by_h and d in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[d, "pred_rate"])]
                        if len(d_acts) == len(q_horizons) and len(d_preds) == len(q_horizons):
                            q_act.append(np.mean(d_acts))
                            q_pred.append(np.mean(d_preds))
                            q_wts.append(wts_dict.get(d, 1.0))
                    if len(q_act) > 0:
                        b_list.append(np.average(np.abs(np.array(q_pred) - np.array(q_act)), weights=q_wts))
            
            mean_n1 = np.mean(batch_n1) if batch_n1 else np.nan
            mean_q1 = np.mean(batch_q1) if batch_q1 else np.nan
            mean_q2 = np.mean(batch_q2) if batch_q2 else np.nan
            score = (0.2 * mean_n1 + 0.4 * mean_q1 + 0.4 * mean_q2) if (pd.notna(mean_n1) and pd.notna(mean_q1) and pd.notna(mean_q2)) else np.nan
            
            grid_results.append({
                "Milk Type": mt,
                "Alpha": alpha_val,
                "Recency Half-Life": rec_wt if rec_wt is not None else "None (Equal)",
                "2024 DEV N+1 MAE": round(mean_n1, 3),
                "2024 DEV Q1 MAE": round(mean_q1, 3),
                "2024 DEV Q2 MAE": round(mean_q2, 3),
                "Composite Score (0.2*N1+0.4*Q1+0.4*Q2)": round(score, 3)
            })
            
    df_grid = pd.DataFrame(grid_results).sort_values("Composite Score (0.2*N1+0.4*Q1+0.4*Q2)")
    return df_grid

def run_dev_tuning():
    print("====================================================================")
    print("RUNNING 2024 DEV-WINDOW HYPERPARAMETER GRID TUNING (TELANGANA DISTRICT)")
    print("Scope: 14 Administrative Districts, 6 Walk-Forward Batches in 2024")
    print("Zero Leakage: Excludes 2025 holdouts completely")
    print("====================================================================")
    
    dist_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf = load_district_pivots()
    
    # Grids
    cow_alphas = [1.0, 3.0, 5.0, 10.0, 20.0, 50.0]
    cow_recencies = [18.0, 24.0, 36.0, 48.0, None]
    
    buf_alphas = [1.0, 5.0, 10.0, 20.0, 50.0]
    buf_recencies = [12.0, 18.0, 24.0, 36.0, None]
    
    print("\n[1/2] Tuning COW Milk Parameters...")
    cow_grid = evaluate_district_dev_grid(tdf, piv_rate_cow, piv_vol_cow, "COW", cow_alphas, cow_recencies)
    best_cow = cow_grid.iloc[0]
    print(f"  -> Best COW: Alpha={best_cow['Alpha']}, Recency={best_cow['Recency Half-Life']} | Score={best_cow['Composite Score (0.2*N1+0.4*Q1+0.4*Q2)']} (Q1={best_cow['2024 DEV Q1 MAE']}, Q2={best_cow['2024 DEV Q2 MAE']})")
    
    print("\n[2/2] Tuning BUFFALO Milk Parameters...")
    buf_grid = evaluate_district_dev_grid(tdf, piv_rate_buf, piv_vol_buf, "BUFFALO", buf_alphas, buf_recencies)
    best_buf = buf_grid.iloc[0]
    print(f"  -> Best BUFFALO: Alpha={best_buf['Alpha']}, Recency={best_buf['Recency Half-Life']} | Score={best_buf['Composite Score (0.2*N1+0.4*Q1+0.4*Q2)']} (Q1={best_buf['2024 DEV Q1 MAE']}, Q2={best_buf['2024 DEV Q2 MAE']})")
    
    df_locked = pd.DataFrame([
        {
            "Milk Type": "COW",
            "Optimal Alpha": best_cow["Alpha"],
            "Optimal Recency Half-Life": best_cow["Recency Half-Life"],
            "2024 DEV N+1 MAE": best_cow["2024 DEV N+1 MAE"],
            "2024 DEV Q1 MAE": best_cow["2024 DEV Q1 MAE"],
            "2024 DEV Q2 MAE": best_cow["2024 DEV Q2 MAE"],
            "CEO Target Q1 (<=5.0)": "MEETS" if best_cow["2024 DEV Q1 MAE"] <= 5.0 else "OVER",
            "CEO Target Q2 (<=8.0)": "MEETS" if best_cow["2024 DEV Q2 MAE"] <= 8.0 else "OVER",
            "Selection Status": "LOCKED FOR PRODUCTION BACKTEST"
        },
        {
            "Milk Type": "BUFFALO",
            "Optimal Alpha": best_buf["Alpha"],
            "Optimal Recency Half-Life": best_buf["Recency Half-Life"],
            "2024 DEV N+1 MAE": best_buf["2024 DEV N+1 MAE"],
            "2024 DEV Q1 MAE": best_buf["2024 DEV Q1 MAE"],
            "2024 DEV Q2 MAE": best_buf["2024 DEV Q2 MAE"],
            "CEO Target Q1 (<=10.0)": "MEETS" if best_buf["2024 DEV Q1 MAE"] <= 10.0 else "OVER",
            "CEO Target Q2 (<=15.0)": "MEETS" if best_buf["2024 DEV Q2 MAE"] <= 15.0 else "OVER",
            "Selection Status": "LOCKED FOR PRODUCTION BACKTEST"
        }
    ])
    
    # Save Report
    try:
        with pd.ExcelWriter(DEV_TUNING_REPORT, engine="openpyxl") as writer:
            df_locked.to_excel(writer, sheet_name="Locked_DEV_Parameters", index=False)
            cow_grid.to_excel(writer, sheet_name="Cow_Grid_Search", index=False)
            buf_grid.to_excel(writer, sheet_name="Buffalo_Grid_Search", index=False)
        print(f"\nTuning report successfully saved to: {DEV_TUNING_REPORT}")
    except PermissionError:
        alt_report = BASE_DIR / "DEV_Tuning_Report_Telangana_District_2024_new.xlsx"
        with pd.ExcelWriter(alt_report, engine="openpyxl") as writer:
            df_locked.to_excel(writer, sheet_name="Locked_DEV_Parameters", index=False)
            cow_grid.to_excel(writer, sheet_name="Cow_Grid_Search", index=False)
            buf_grid.to_excel(writer, sheet_name="Buffalo_Grid_Search", index=False)
        print(f"\nTuning report (alt) saved to: {alt_report}")

    return best_cow, best_buf

if __name__ == "__main__":
    run_dev_tuning()
