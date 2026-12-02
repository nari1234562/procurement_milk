# ==============================================================================
# STEP 4: MODEL SPECIFICATIONS & EXPLANABILITY REPORT
# ==============================================================================
# Refinements & Defect Fixes:
# 1. 100% Architecture Alignment: Explains the EXACT 6 horizon models (h=1..6)
#    fitted in step2 (backtest) and step3 (forecast). No mismatched Q1/Q2 direct models.
# 2. Imports from config.py (centralized paths & locked parameters).
# 3. Produces mathematical equations, driver rankings, and standardized feature weights.
# 4. Exports Horizon_Models_Report.xlsx for executive review.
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

from config import (
    CLEAN_TRAIN_FILE, MODEL_EXPLANATION_REPORT, MODEL_PARAMS
)

def run_model_explanations():
    print("====================================================================")
    print("GENERATING HORIZON MODEL SPECIFICATIONS & DRIVER REPORTS")
    print("Explaining the EXACT 6 Horizon Models (N+1 to N+6) Used in Backtest & Forecast")
    print("====================================================================")
    
    tdf = pd.read_csv(CLEAN_TRAIN_FILE)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])
    
    latest_month = tdf["origin"].max()
    
    model_summary_rows = []
    feature_weight_rows = []
    
    for mt in ["COW", "BUFFALO"]:
        cfg = MODEL_PARAMS[mt]
        alpha_val = cfg["alpha"]
        rec_wt = cfg["recency"]
        horizon_feats_map = cfg["horizon_feats"]
        
        mt_tdf = tdf[tdf["milk_type"] == mt].copy()
        
        for h in range(1, 7):
            h_feats = [f for f in horizon_feats_map[h] if f in mt_tdf.columns]
            train = mt_tdf[(mt_tdf["horizon"] == h) & mt_tdf["target"].notna()].copy()
            
            age = (latest_month - train["target_month"]).dt.days / 30.4
            sample_weight = np.exp(-np.log(2.0) * age / rec_wt) if rec_wt is not None else np.ones(len(train))
            
            imputer = SimpleImputer(strategy="median")
            scaler = StandardScaler()
            ridge = Ridge(alpha=alpha_val)
            
            X_imp = imputer.fit_transform(train[h_feats])
            X_scaled = scaler.fit_transform(X_imp)
            ridge.fit(X_scaled, train["target"], sample_weight=sample_weight)
            
            # Standardized coefficients
            coefs = ridge.coef_
            intercept = ridge.intercept_
            r2 = ridge.score(X_scaled, train["target"], sample_weight=sample_weight)
            
            # Top drivers
            df_feat = pd.DataFrame({
                "Feature": h_feats,
                "Standardized_Weight": coefs,
                "Abs_Weight": np.abs(coefs)
            }).sort_values("Abs_Weight", ascending=False).reset_index(drop=True)
            
            top3 = ", ".join([f"{r['Feature']} ({r['Standardized_Weight']:+.2f})" for _, r in df_feat.head(3).iterrows()])
            
            model_summary_rows.append({
                "Milk Type": mt.title(),
                "Horizon": f"N+{h}",
                "Training Samples": len(train),
                "Regularization Alpha": alpha_val,
                "Recency Half-Life": f"{rec_wt} months",
                "Model R-Squared": round(r2, 3),
                "Intercept (Baseline Delta)": round(intercept, 2),
                "Top 3 Economic Drivers": top3
            })
            
            for rank, (_, r) in enumerate(df_feat.iterrows(), 1):
                feature_weight_rows.append({
                    "Milk Type": mt.title(),
                    "Horizon": f"N+{h}",
                    "Rank": rank,
                    "Feature": r["Feature"],
                    "Standardized Beta Weight": round(r["Standardized_Weight"], 4),
                    "Direction": "Positive Impact" if r["Standardized_Weight"] > 0 else "Negative Impact"
                })
                
    df_models = pd.DataFrame(model_summary_rows)
    df_weights = pd.DataFrame(feature_weight_rows)
    
    with pd.ExcelWriter(MODEL_EXPLANATION_REPORT, engine="openpyxl") as writer:
        df_models.to_excel(writer, sheet_name="Horizon_Models_Summary", index=False)
        df_weights.to_excel(writer, sheet_name="Feature_Weights_Detail", index=False)
        
    print(f"\nModel explanation report saved successfully to: {MODEL_EXPLANATION_REPORT}")
    print("\n=== HORIZON MODELS SPECIFICATION SUMMARY ===")
    print(df_models[["Milk Type", "Horizon", "Regularization Alpha", "Recency Half-Life", "Model R-Squared", "Top 3 Economic Drivers"]].to_string())

if __name__ == "__main__":
    run_model_explanations()
