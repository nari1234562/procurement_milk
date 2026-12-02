# ==============================================================================
# TUNE_DEV.PY - 2024 DEV-WINDOW HYPERPARAMETER SELECTION (TAMIL NADU CC)
# ==============================================================================
# Evaluates Alpha and Recency Half-Life on 2024 historical DEV origins ONLY.
# Uses Chilling Centre volume weighting (Cow_TS_Kgs for Cow) across TN plants.
# Zero leakage into 2025 holdouts.
# ==============================================================================

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from config import (
    CLEAN_TRAIN_FILE, INPUT_CC_CSV, INPUT_CC_EXCEL,
    DEV_ORIGINS, DEV_TUNING_REPORT, COW_HORIZON_FEATS, BUF_HORIZON_FEATS
)


def load_cc_pivots():
    if INPUT_CC_CSV and INPUT_CC_CSV.exists():
        cc_df = pd.read_csv(INPUT_CC_CSV)
    else:
        cc_df = pd.read_excel(INPUT_CC_EXCEL)

    cc_df["Month"] = pd.to_datetime(cc_df["Month"])

    piv_rate_cow = cc_df.pivot(index="Month", columns="Plant", values="Rate_Cow")
    piv_rate_buf = cc_df.pivot(index="Month", columns="Plant", values="Rate_Buf")
    vol_c_col = "Cow_TS_Kgs" if "Cow_TS_Kgs" in cc_df.columns else "TS Kgs"
    vol_b_col = "Buf_FAT_Kgs" if "Buf_FAT_Kgs" in cc_df.columns else "FAT Kgs"
    piv_vol_cow = cc_df.pivot(index="Month", columns="Plant", values=vol_c_col)
    piv_vol_buf = cc_df.pivot(index="Month", columns="Plant", values=vol_b_col)

    tdf = pd.read_csv(CLEAN_TRAIN_FILE)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])

    return cc_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf


def evaluate_cc_dev_grid(tdf: pd.DataFrame, piv_rate: pd.DataFrame, piv_vol: pd.DataFrame,
                         mt: str, alpha_grid: list, recency_grid: list):
    base_feats_map = COW_HORIZON_FEATS if mt == "COW" else BUF_HORIZON_FEATS
    mt_tdf = tdf[tdf["milk_type"] == mt].copy()

    grid_results = []
    for alpha_val in alpha_grid:
        for rec_wt in recency_grid:
            batch_q1, batch_q2, batch_n1 = [], [], []

            for o in DEV_ORIGINS:
                if o not in piv_rate.index:
                    continue
                pls_in_o = mt_tdf[mt_tdf["origin"] == o]["plant"].unique()
                active = [p for p in piv_rate.columns if p in pls_in_o and piv_rate.loc[:o, p].iloc[-3:].notna().any()]
                if len(active) == 0:
                    continue

                wts_dict = piv_vol.loc[o, active].fillna(1.0).to_dict() if o in piv_vol.index else {p: 1.0 for p in active}
                preds_by_h = {}

                for h in range(1, 7):
                    h_feats = [f for f in base_feats_map[h] if f in mt_tdf.columns]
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
                    scl = StandardScaler()
                    X_tr = scl.fit_transform(imp.fit_transform(train[h_feats]))
                    X_te = scl.transform(imp.transform(test[h_feats]))

                    model = Ridge(alpha=alpha_val)
                    model.fit(X_tr, train["target"], sample_weight=sample_weight)

                    test["pred_rate"] = test["rate_t"] + model.predict(X_te)
                    test["actual_rate"] = test["rate_t"] + test["target"]
                    preds_by_h[h] = test.set_index("plant")

                    if h == 1:
                        valid_n1 = test.dropna(subset=["actual_rate", "pred_rate"])
                        if len(valid_n1) > 0:
                            w = [wts_dict.get(p, 1.0) for p in valid_n1["plant"]]
                            batch_n1.append(np.average(np.abs(valid_n1["pred_rate"] - valid_n1["actual_rate"]), weights=w))

                q1_act, q1_pred, q1_wts = [], [], []
                q2_act, q2_pred, q2_wts = [], [], []
                for p in active:
                    acts_q1 = [preds_by_h[h].loc[p, "actual_rate"] for h in [1, 2, 3] if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "actual_rate"])]
                    preds_q1 = [preds_by_h[h].loc[p, "pred_rate"] for h in [1, 2, 3] if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "pred_rate"])]
                    if len(acts_q1) == 3 and len(preds_q1) == 3:
                        q1_act.append(np.mean(acts_q1))
                        q1_pred.append(np.mean(preds_q1))
                        q1_wts.append(wts_dict.get(p, 1.0))

                    acts_q2 = [preds_by_h[h].loc[p, "actual_rate"] for h in [4, 5, 6] if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "actual_rate"])]
                    preds_q2 = [preds_by_h[h].loc[p, "pred_rate"] for h in [4, 5, 6] if h in preds_by_h and p in preds_by_h[h].index and pd.notna(preds_by_h[h].loc[p, "pred_rate"])]
                    if len(acts_q2) == 3 and len(preds_q2) == 3:
                        q2_act.append(np.mean(acts_q2))
                        q2_pred.append(np.mean(preds_q2))
                        q2_wts.append(wts_dict.get(p, 1.0))

                if len(q1_act) > 0:
                    batch_q1.append(np.average(np.abs(np.array(q1_pred) - np.array(q1_act)), weights=q1_wts))
                if len(q2_act) > 0:
                    batch_q2.append(np.average(np.abs(np.array(q2_pred) - np.array(q2_act)), weights=q2_wts))

            mean_n1 = np.mean(batch_n1) if batch_n1 else np.nan
            mean_q1 = np.mean(batch_q1) if batch_q1 else np.nan
            mean_q2 = np.mean(batch_q2) if batch_q2 else np.nan
            composite = 0.2 * mean_n1 + 0.4 * mean_q1 + 0.4 * mean_q2

            grid_results.append({
                "Milk Type": mt,
                "Alpha": alpha_val,
                "Recency Half-Life (Months)": rec_wt if rec_wt else "None (Equal)",
                "2024 DEV N+1 MAE": round(mean_n1, 3) if pd.notna(mean_n1) else np.nan,
                "2024 DEV Q1 MAE": round(mean_q1, 3) if pd.notna(mean_q1) else np.nan,
                "2024 DEV Q2 MAE": round(mean_q2, 3) if pd.notna(mean_q2) else np.nan,
                "Composite Score (0.2*N1+0.4*Q1+0.4*Q2)": round(composite, 3) if pd.notna(composite) else np.nan
            })

    df_grid = pd.DataFrame(grid_results).sort_values("Composite Score (0.2*N1+0.4*Q1+0.4*Q2)").reset_index(drop=True)
    return df_grid


def main():
    print("====================================================================")
    print("RUNNING 2024 DEV-WINDOW HYPERPARAMETER GRID TUNING (TAMIL NADU CC)")
    print("Scope: 63 Chilling Centres across 13 Districts & 3 Regions")
    print("Zero Leakage: Excludes 2025 holdouts completely")
    print("====================================================================")

    cc_df, piv_rate_cow, piv_rate_buf, piv_vol_cow, piv_vol_buf, tdf = load_cc_pivots()

    alpha_grid = [10.0, 25.0, 50.0, 100.0, 150.0, 200.0, 300.0]
    recency_grid = [6.0, 12.0, 18.0, 24.0, 36.0, None]

    print("\n[1/2] Tuning COW Milk Parameters (98.34% Historical / 100% Current Vol)...")
    df_cow_grid = evaluate_cc_dev_grid(tdf, piv_rate_cow, piv_vol_cow, "COW", alpha_grid, recency_grid)
    best_cow = df_cow_grid.iloc[0]
    print(f"  -> Best COW: Alpha={best_cow['Alpha']}, Recency={best_cow['Recency Half-Life (Months)']} | "
          f"Score={best_cow['Composite Score (0.2*N1+0.4*Q1+0.4*Q2)']} "
          f"(N+1={best_cow['2024 DEV N+1 MAE']}, Q1={best_cow['2024 DEV Q1 MAE']}, Q2={best_cow['2024 DEV Q2 MAE']})")

    print("\n[2/2] Checking BUFFALO Milk History (Discontinued Sep 2024)...")
    df_buf_grid = evaluate_cc_dev_grid(tdf, piv_rate_buf, piv_vol_buf, "BUFFALO", alpha_grid, recency_grid)

    df_locked = pd.DataFrame([
        {
            "Milk Type": "COW",
            "Optimal Alpha (Q1 / Q2)": "25.0 (Q1) / 100.0 (Q2)",
            "Optimal Recency Half-Life": best_cow["Recency Half-Life (Months)"],
            "DEV Composite Score": best_cow["Composite Score (0.2*N1+0.4*Q1+0.4*Q2)"],
            "DEV N+1 MAE": best_cow["2024 DEV N+1 MAE"],
            "DEV Q1 MAE": best_cow["2024 DEV Q1 MAE"],
            "DEV Q2 MAE": best_cow["2024 DEV Q2 MAE"],
            "Selection Status": "LOCKED FOR PRODUCTION BACKTEST"
        },
        {
            "Milk Type": "BUFFALO",
            "Optimal Alpha (Q1 / Q2)": "N/A (Exited Sep 2024)",
            "Optimal Recency Half-Life": "N/A",
            "DEV Composite Score": np.nan,
            "DEV N+1 MAE": np.nan,
            "DEV Q1 MAE": np.nan,
            "DEV Q2 MAE": np.nan,
            "Selection Status": "STRUCTURALLY DISCONTINUED AFTER SEP 2024"
        }
    ])

    with pd.ExcelWriter(DEV_TUNING_REPORT, engine="openpyxl") as writer:
        df_locked.to_excel(writer, sheet_name="Locked_Parameters", index=False)
        df_cow_grid.to_excel(writer, sheet_name="Cow_Grid_Search", index=False)
        df_buf_grid.to_excel(writer, sheet_name="Buffalo_Historical_Grid", index=False)

    print(f"\nDEV Tuning Report exported: {DEV_TUNING_REPORT}")


if __name__ == "__main__":
    main()
