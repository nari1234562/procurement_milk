import pandas as pd
import numpy as np

dump_path = r"C:\Users\shash\Downloads\Dump_State_Wise.xlsx"
print("Loading Andhra Pradesh sheet...")
df_raw = pd.read_excel(dump_path, sheet_name="Andhra Pradesh")
print(f"Raw AP shape: {df_raw.shape}")
print(f"Columns: {df_raw.columns.tolist()}")

# Check nulls and zeros
null_base = df_raw["Base Price"].isna().sum()
null_net = df_raw["Net Price"].isna().sum()
zero_base = (df_raw["Base Price"] == 0).sum()
zero_net = (df_raw["Net Price"] == 0).sum()
print(f"Null Base Price: {null_base}, Null Net Price: {null_net}")
print(f"Zero Base Price: {zero_base}, Zero Net Price: {zero_net}")

zero_ts = (df_raw["TS Kgs"] == 0).sum()
zero_fat = (df_raw["FAT Kgs"] == 0).sum()
zero_snf = (df_raw["SNF Kgs"] == 0).sum()
zero_qty = (df_raw["QTY(Ltr)"] == 0).sum()
print(f"Zero TS Kgs: {zero_ts}, Zero FAT Kgs: {zero_fat}, Zero SNF Kgs: {zero_snf}, Zero Qty: {zero_qty}")

# Species breakdown
df_raw["MilkType_clean"] = df_raw["MilkType"].astype(str).str.strip().str.upper()
print(f"MilkType distribution: {df_raw['MilkType_clean'].value_counts().to_dict()}")

cow_mask = df_raw["MilkType_clean"].str.contains("COW")
buff_mask = df_raw["MilkType_clean"].str.contains("BUFFALO")

cow_vol = df_raw.loc[cow_mask, "QTY(Ltr)"].sum()
buff_vol = df_raw.loc[buff_mask, "QTY(Ltr)"].sum()
tot_vol = df_raw["QTY(Ltr)"].sum()
print(f"Total Vol: {tot_vol:,.0f} | Cow: {cow_vol:,.0f} ({cow_vol/tot_vol*100:.2f}%) | Buffalo: {buff_vol:,.0f} ({buff_vol/tot_vol*100:.2f}%)")

tot_net_turnover = df_raw["Net Price"].sum()
tot_base_turnover = df_raw["Base Price"].sum()
print(f"Net Turnover: Rs {tot_net_turnover:,.2f}")
print(f"Base Turnover: Rs {tot_base_turnover:,.2f}")

# Date range
print(f"Min month: {df_raw['Month'].min()}, Max month: {df_raw['Month'].max()}")
print(f"Unique plants: {df_raw['Plant'].nunique()}")
print(f"Unique regions: {df_raw['Region'].unique().tolist()}")

# Check negative values
neg_qty = (df_raw["QTY(Ltr)"] < 0).sum()
neg_net = (df_raw["Net Price"] < 0).sum()
neg_base = (df_raw["Base Price"] < 0).sum()
print(f"Negative Qty: {neg_qty}, Negative Net Price: {neg_net}, Negative Base Price: {neg_base}")
