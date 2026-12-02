# ==============================================================================
# TUNE_DEV.PY - 2024 DEV-WINDOW HYPERPARAMETER SELECTION & VERIFICATION (DISTRICT LEVEL)
# ==============================================================================
# Evaluates Alpha, Recency Half-Life, and spread_st on 2024 historical origins ONLY.
# Uses district volume weighting (TS Kgs for Cow, FAT Kgs for Buffalo).
# Finds the best parameters on DEV window (2024), locks them, and exports report.
# ==============================================================================

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Load central configuration
from config import (
    CLEAN_TRAIN_FILE, INPUT_DISTRICT_CSV, INPUT_DISTRICT_EXCEL,
    DEV_ORIGINS, DEV_TUNING_REPORT, COW_HORIZON_FEATS, BUF_HORIZON_FEATS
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
    
    return dist_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf

def evaluate_district_dev_grid(tdf: pd.DataFrame, piv_rate: pd.DataFrame, piv_vol: pd.DataFrame,
                               mt: str, alpha_grid: list, recency_grid: list, use_spread_st: bool = False):
    mt_tdf = tdf[tdf["milk_type"] == mt].copy()
    base_feats_map = COW_HORIZON_FEATS if mt == "COW" else BUF_HORIZON_FEATS
    
    grid_results = []
    
    for alpha_val in alpha_grid:
        for rec_wt in recency_grid:
            batch_q1, batch_q2, batch_n1 = [], [], []
            
            for o in DEV_ORIGINS:
                if o not in piv_rate.index:
                    continue
                
                # Active districts with at least 3 months history and present in mt_tdf for origin o
                districts_in_origin = mt_tdf[mt_tdf["origin"] == o]["district"].unique()
                active = [d for d in piv_rate.columns if d in districts_in_origin and piv_rate.loc[:o, d].iloc[-3:].notna().all()]
                if len(active) == 0:
                    continue
                wts_dict = piv_vol.loc[o, active].fillna(1.0).to_dict() if o in piv_vol.index else {d: 1.0 for d in active}
                
                preds_by_h = {}
                for h in range(1, 7):
                    h_feats = base_feats_map[h].copy()
                    if use_spread_st and "spread_st" not in h_feats:
                        h_feats.append("spread_st")
                    elif not use_spread_st and "spread_st" in h_feats:
                        h_feats.remove("spread_st")
                    h_feats = [f for f in h_feats if f in mt_tdf.columns]
                    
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
            
            avg_n1 = np.mean(batch_n1) if batch_n1 else np.nan
            avg_q1 = np.mean(batch_q1) if batch_q1 else np.nan
            avg_q2 = np.mean(batch_q2) if batch_q2 else np.nan
            comp = (avg_q1 + avg_q2) / 2.0 if pd.notna(avg_q1) and pd.notna(avg_q2) else np.nan
            
            grid_results.append({
                "Milk Type": mt.title(),
                "Alpha": alpha_val,
                "Recency Half-Life": str(rec_wt) if rec_wt is not None else "None",
                "Includes spread_st": use_spread_st,
                "DEV N+1 Weighted MAE": round(avg_n1, 3),
                "DEV Q1 Weighted MAE": round(avg_q1, 3),
                "DEV Q2 Weighted MAE": round(avg_q2, 3),
                "DEV Composite (Q1+Q2)/2": round(comp, 3)
            })
            
    return pd.DataFrame(grid_results).sort_values("DEV Composite (Q1+Q2)/2")

def main():
    print("====================================================================")
    print("RUNNING DISTRICT-LEVEL DEV-WINDOW (2024 ORIGINS) HYPERPARAMETER TUNING")
    print(f"Origins: {[d.strftime('%Y-%m') for d in DEV_ORIGINS]}")
    print("====================================================================")
    
    tdf = pd.read_csv(CLEAN_TRAIN_FILE)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])
    
    dist_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf = load_district_pivots()
    
    # 1. Cow Tuning
    print("\n--- Tuning District Cow Models on 2024 DEV Window ---")
    cow_res_base = evaluate_district_dev_grid(tdf, piv_rate_cow, piv_vol_cow, "COW", [1.0, 3.0, 5.0, 10.0, 20.0], [24.0, 36.0, 48.0, None], use_spread_st=False)
    cow_res_with_spread = evaluate_district_dev_grid(tdf, piv_rate_cow, piv_vol_cow, "COW", [3.0, 20.0], [36.0, None], use_spread_st=True)
    
    df_cow = pd.concat([cow_res_base, cow_res_with_spread], ignore_index=True).sort_values("DEV Composite (Q1+Q2)/2")
    best_cow = df_cow.iloc[0]
    print(f"Best Cow Config: Alpha={best_cow['Alpha']}, Recency={best_cow['Recency Half-Life']}, spread_st={best_cow['Includes spread_st']}")
    print(f"DEV Window Scores: N+1={best_cow['DEV N+1 Weighted MAE']}, Q1={best_cow['DEV Q1 Weighted MAE']}, Q2={best_cow['DEV Q2 Weighted MAE']}")
    
    # 2. Buffalo Tuning
    print("\n--- Tuning District Buffalo Models on 2024 DEV Window ---")
    buf_res_base = evaluate_district_dev_grid(tdf, piv_rate_buf, piv_vol_buf, "BUFFALO", [5.0, 10.0, 20.0, 50.0], [12.0, 18.0, 24.0, None], use_spread_st=False)
    buf_res_with_spread = evaluate_district_dev_grid(tdf, piv_rate_buf, piv_vol_buf, "BUFFALO", [20.0], [18.0], use_spread_st=True)
    
    df_buf = pd.concat([buf_res_base, buf_res_with_spread], ignore_index=True).sort_values("DEV Composite (Q1+Q2)/2")
    best_buf = df_buf.iloc[0]
    print(f"Best Buffalo Config: Alpha={best_buf['Alpha']}, Recency={best_buf['Recency Half-Life']}, spread_st={best_buf['Includes spread_st']}")
    print(f"DEV Window Scores: N+1={best_buf['DEV N+1 Weighted MAE']}, Q1={best_buf['DEV Q1 Weighted MAE']}, Q2={best_buf['DEV Q2 Weighted MAE']}")
    
    # Dynamic target check evaluation
    cow_q1_target = 5.0
    cow_q2_target = 8.0
    cow_meets = (best_cow["DEV Q1 Weighted MAE"] <= cow_q1_target) and (best_cow["DEV Q2 Weighted MAE"] <= cow_q2_target)
    cow_target_status = "MEETS TARGET (DEV)" if cow_meets else f"OVER TARGET on 2024 DEV (Q1={best_cow['DEV Q1 Weighted MAE']}, Q2={best_cow['DEV Q2 Weighted MAE']} vs Target 5/8; driven by 2024 Govt Subsidy Disruption)"
    
    # 3. Locked Parameters Summary
    locked_summary = pd.DataFrame([
        {
            "Milk Type": "Cow",
            "Tuned On": "2024 DEV Window (6 Batches)",
            "Optimal Alpha (DEV)": best_cow["Alpha"],
            "Optimal Recency Half-Life": best_cow["Recency Half-Life"],
            "Includes spread_st": best_cow["Includes spread_st"],
            "DEV N+1 MAE": best_cow["DEV N+1 Weighted MAE"],
            "DEV Q1 MAE": best_cow["DEV Q1 Weighted MAE"],
            "DEV Q2 MAE": best_cow["DEV Q2 Weighted MAE"],
            "Target Evaluation": cow_target_status,
            "Locked Config Parameter": f"Alpha={best_cow['Alpha']}, Recency={best_cow['Recency Half-Life']} (District DEV Winner)"
        },
        {
            "Milk Type": "Buffalo",
            "Tuned On": "2024 DEV Window (6 Batches)",
            "Optimal Alpha (DEV)": best_buf["Alpha"],
            "Optimal Recency Half-Life": best_buf["Recency Half-Life"],
            "Includes spread_st": best_buf["Includes spread_st"],
            "DEV N+1 MAE": best_buf["DEV N+1 Weighted MAE"],
            "DEV Q1 MAE": best_buf["DEV Q1 Weighted MAE"],
            "DEV Q2 MAE": best_buf["DEV Q2 Weighted MAE"],
            "Target Evaluation": "Baseline Established (No contract SLA)",
            "Locked Config Parameter": f"Alpha={best_buf['Alpha']}, Recency={best_buf['Recency Half-Life']} (District DEV Winner)"
        }
    ])
    
    with pd.ExcelWriter(DEV_TUNING_REPORT, engine="openpyxl") as writer:
        locked_summary.to_excel(writer, sheet_name="Locked_Parameters", index=False)
        df_cow.to_excel(writer, sheet_name="Cow_Grid_Search", index=False)
        df_buf.to_excel(writer, sheet_name="Buffalo_Grid_Search", index=False)
        
    print(f"\nDistrict DEV Window Tuning Report saved successfully to: {DEV_TUNING_REPORT}")

if __name__ == "__main__":
    main()
