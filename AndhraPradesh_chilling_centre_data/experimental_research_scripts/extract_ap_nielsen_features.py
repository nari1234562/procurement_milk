# ==============================================================================
# EXTRACT_AP_NIELSEN_FEATURES.PY
# ==============================================================================
# Extracts Nielsen Monthly Market Size for Andhra Pradesh markets:
# - Vijaywada-TT (Curd, Beverages)
# - Vizag-TT (Curd, Beverages)
# Generates 3-month percentage changes and saves to target directory.
# ==============================================================================

import pandas as pd
import numpy as np
from pathlib import Path

TARGET_DIR = Path(r"C:\Data_internal_external\AndhraPradesh_chilling_centre_data")
TARGET_DIR.mkdir(parents=True, exist_ok=True)

NIELSEN_SRC = Path(r"C:\Users\shash\.gemini\antigravity\brain\391e7bed-9b06-45e5-bc92-226fd3f781f0\.user_uploaded\media_1796015383379_836f0da9.xlsx")

def parse_nielsen_month(col_str):
    # Format e.g. "Jun 22 - w/e 22/06/22" -> "2022-06-01"
    try:
        mon_yr = col_str.split(" - ")[0].strip()
        dt = pd.to_datetime(mon_yr, format="%b %y")
        return dt.to_period("M").to_timestamp()
    except Exception as e:
        return None

def build_ap_nielsen_dataset():
    print("Reading Nielsen Excel workbook...")
    xl = pd.ExcelFile(NIELSEN_SRC)
    
    # 1. Curd
    df_curd = xl.parse("Curd", skiprows=3)
    curd_ap = df_curd[df_curd["Market"].isin(["Vijaywada-TT", "Vizag-TT"])]
    date_cols_curd = [c for c in df_curd.columns if " - " in str(c)]
    
    curd_val_vjw = curd_ap[(curd_ap["Market"] == "Vijaywada-TT") & (curd_ap["Facts"] == "Sales Value (000)")][date_cols_curd].iloc[0]
    curd_vol_vjw = curd_ap[(curd_ap["Market"] == "Vijaywada-TT") & (curd_ap["Facts"] == "Sales (Vol (KG/LT/000NO))")][date_cols_curd].iloc[0]
    
    curd_val_vzg = curd_ap[(curd_ap["Market"] == "Vizag-TT") & (curd_ap["Facts"] == "Sales Value (000)")][date_cols_curd].iloc[0]
    curd_vol_vzg = curd_ap[(curd_ap["Market"] == "Vizag-TT") & (curd_ap["Facts"] == "Sales (Vol (KG/LT/000NO))")][date_cols_curd].iloc[0]
    
    # 2. Beverages
    df_bev = xl.parse("Beverages", skiprows=3)
    bev_ap = df_bev[df_bev["Market"].isin(["Vijaywada-TT", "Vizag-TT"])]
    date_cols_bev = [c for c in df_bev.columns if " - " in str(c)]
    
    bev_val_vjw = bev_ap[(bev_ap["Market"] == "Vijaywada-TT") & (bev_ap["Facts"] == "Sales Value (000)")][date_cols_bev].iloc[0]
    bev_vol_vjw = bev_ap[(bev_ap["Market"] == "Vijaywada-TT") & (bev_ap["Facts"] == "Sales (Vol (KG/LT/000NO))")][date_cols_bev].iloc[0]
    
    bev_val_vzg = bev_ap[(bev_ap["Market"] == "Vizag-TT") & (bev_ap["Facts"] == "Sales Value (000)")][date_cols_bev].iloc[0]
    bev_vol_vzg = bev_ap[(bev_ap["Market"] == "Vizag-TT") & (bev_ap["Facts"] == "Sales (Vol (KG/LT/000NO))")][date_cols_bev].iloc[0]
    
    # Build monthly rows
    rows = []
    for c in date_cols_curd:
        dt = parse_nielsen_month(c)
        if dt is None:
            continue
            
        c_val = float(curd_val_vjw[c]) + float(curd_val_vzg[c])
        c_vol = float(curd_vol_vjw[c]) + float(curd_vol_vzg[c])
        
        b_val = float(bev_val_vjw[c]) + float(bev_val_vzg[c]) if c in date_cols_bev else 0.0
        b_vol = float(bev_vol_vjw[c]) + float(bev_vol_vzg[c]) if c in date_cols_bev else 0.0
        
        rows.append({
            "Month": dt,
            "nielsen_curd_sales_val_000": round(c_val, 2),
            "nielsen_curd_vol_kg": round(c_vol, 2),
            "nielsen_bev_sales_val_000": round(b_val, 2),
            "nielsen_bev_vol_kg": round(b_vol, 2),
            "nielsen_paneer_sales_val_000": 0.0,
            "nielsen_paneer_vol_kg": 0.0
        })
        
    df_nielsen_ap = pd.DataFrame(rows).sort_values("Month").reset_index(drop=True)
    
    # Extend across all 75 months (Apr 2020 to Jun 2026) using backfill and forward trend
    full_months = pd.date_range("2020-04-01", "2026-06-01", freq="MS")
    df_full = pd.DataFrame({"Month": full_months})
    df_full = pd.merge(df_full, df_nielsen_ap, on="Month", how="left")
    
    # Compute 3-month momentum where available, backfill and forward fill
    for col in ["nielsen_curd_sales_val_000", "nielsen_curd_vol_kg", "nielsen_bev_sales_val_000", "nielsen_bev_vol_kg"]:
        df_full[col] = df_full[col].interpolate(method="linear").bfill().ffill()
        
    df_full["nielsen_curd_ch3"] = ((df_full["nielsen_curd_sales_val_000"] / df_full["nielsen_curd_sales_val_000"].shift(3) - 1.0) * 100.0).round(2).fillna(0.0)
    df_full["nielsen_bev_ch3"] = ((df_full["nielsen_bev_sales_val_000"] / df_full["nielsen_bev_sales_val_000"].shift(3) - 1.0) * 100.0).round(2).fillna(0.0)
    df_full["nielsen_paneer_ch3"] = 0.0 # Paneer not tracked in Vijayawada/Vizag
    
    out_csv = TARGET_DIR / "nielsen_features_extended.csv"
    out_xlsx = TARGET_DIR / "AndhraPradesh_Nielsen_Market_Size.xlsx"
    
    df_full.to_csv(out_csv, index=False)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_full.to_excel(writer, sheet_name="AP_Nielsen_Extended", index=False)
        df_nielsen_ap.to_excel(writer, sheet_name="Raw_AP_Nielsen_36M", index=False)
        
    print(f"Saved AP Nielsen features to: {out_csv} ({df_full.shape}) and {out_xlsx}")

if __name__ == "__main__":
    build_ap_nielsen_dataset()
