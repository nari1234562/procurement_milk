import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

import config


def run_final_forecast():
    cc_df = pd.read_csv(config.SUMMARY_CSV)
    cc_df["Month"] = pd.to_datetime(cc_df["Month"])
    piv_rate = cc_df.pivot(index="Month", columns="Plant", values="Rate_Cow")
    piv_vol = cc_df.pivot(index="Month", columns="Plant", values="Cow_TS_Kgs")

    tdf = pd.read_csv(config.TRAIN_TABLE_CSV)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])
    c_tdf = tdf[tdf["milk_type"] == "COW"].copy()

    origin = pd.Timestamp(config.FORECAST_ORIGIN)
    ps = c_tdf[c_tdf["origin"] == origin]["plant"].unique()
    active = [p for p in piv_rate.columns if p in ps and piv_rate.loc[:origin, p].iloc[-3:].notna().any()]
    closed = [p for p in piv_rate.columns if p not in active]
    wts = piv_vol.loc[origin, active].fillna(1.0).to_dict() if origin in piv_vol.index else {p: 1.0 for p in active}

    a1 = config.MODEL_PARAMS["alpha_q1"]
    a2 = config.MODEL_PARAMS["alpha_q2"]
    rec1 = config.MODEL_PARAMS["recency_q1"]
    rec2 = config.MODEL_PARAMS["recency_q2"]
    s1 = config.MODEL_PARAMS["shrink_q1"]
    s2 = config.MODEL_PARAMS["shrink_q2"]

    detail_rows = []
    coef_rows = []
    meta_rows = []

    for h in range(1, 7):
        h_feats = [f for f in (config.COW_Q1_FEATS if h <= 3 else config.COW_Q2_FEATS) if f in c_tdf.columns]
        train = c_tdf[(c_tdf["horizon"] == h) & (c_tdf["target_month"] <= origin) & c_tdf["target"].notna()].copy()
        test = c_tdf[(c_tdf["horizon"] == h) & (c_tdf["origin"] == origin) & c_tdf["plant"].isin(active)].copy()

        rec = rec1 if h <= 3 else rec2
        if rec is not None:
            age = (origin - train["target_month"]).dt.days / 30.4
            sw = np.exp(-np.log(2.0) * age / rec)
        else:
            sw = np.ones(len(train))

        imp = SimpleImputer(strategy="median", keep_empty_features=True)
        scl = StandardScaler()
        X_tr = scl.fit_transform(imp.fit_transform(train[h_feats]))
        X_te = scl.transform(imp.transform(test[h_feats]))
        alpha = a1 if h <= 3 else a2
        factor = s1 if h <= 3 else s2

        model = Ridge(alpha=alpha).fit(X_tr, train["target"], sample_weight=sw)
        p = model.predict(X_te) * factor
        test["pred_delta"] = p
        test["pred_rate"] = test["rate_t"] + p
        test["weight"] = test["plant"].map(lambda pl: wts.get(pl, 1.0))

        for _, r in test.iterrows():
            detail_rows.append({
                "Origin": origin.strftime("%Y-%m-%d"),
                "Horizon": f"N+{h}",
                "Forecast_Month": r["target_month"].strftime("%Y-%m"),
                "Plant": int(r["plant"]),
                "Plant_Desc": r["plant_desc"],
                "District": r["district"],
                "Region": r["region"],
                "Weight_Cow_TS": round(float(r["weight"]), 2),
                "Jun_2026_Rate": round(float(r["rate_t"]), 2),
                "Pred_Delta": round(float(r["pred_delta"]), 2),
                "Pred_Rate": round(float(r["pred_rate"]), 2),
            })

        for feat, coef in zip(h_feats, model.coef_):
            coef_rows.append({
                "Horizon": f"N+{h}",
                "Feature": feat,
                "Std_Coef": round(float(coef), 4),
                "Abs_Std_Coef": round(abs(float(coef)), 4),
            })

        top_idx = np.argsort(np.abs(model.coef_))[::-1][:5]
        top_str = ", ".join(f"{h_feats[i]} ({model.coef_[i]:+.2f})" for i in top_idx)
        meta_rows.append({
            "Horizon": f"N+{h}",
            "Train_Rows": len(train),
            "Test_Plants": len(test),
            "Features_Used": len(h_feats),
            "Ridge_Alpha": alpha,
            "Intercept": round(float(model.intercept_), 3),
            "Top_5_Drivers": top_str,
        })

    detail_df = pd.DataFrame(detail_rows)
    coef_df = pd.DataFrame(coef_rows).sort_values(["Horizon", "Abs_Std_Coef"], ascending=[True, False])
    meta_df = pd.DataFrame(meta_rows)

    jun_actual = float(np.average(
        [piv_rate.loc[origin, p] for p in active],
        weights=[wts.get(p, 1.0) for p in active]
    ))

    state_rows = [{"Month": "2026-06 (Actual)", "Horizon": "N+0", "Weighted_Cow_Rate": round(jun_actual, 2), "Delta_vs_Jun26": 0.00}]
    for h in range(1, 7):
        sub = detail_df[detail_df["Horizon"] == f"N+{h}"]
        w_rate = float(np.average(sub["Pred_Rate"], weights=sub["Weight_Cow_TS"]))
        state_rows.append({
            "Month": sub["Forecast_Month"].iloc[0],
            "Horizon": f"N+{h}",
            "Weighted_Cow_Rate": round(w_rate, 2),
            "Delta_vs_Jun26": round(w_rate - jun_actual, 2),
        })

    q1_rates = [r["Weighted_Cow_Rate"] for r in state_rows if r["Horizon"] in ["N+1", "N+2", "N+3"]]
    q2_rates = [r["Weighted_Cow_Rate"] for r in state_rows if r["Horizon"] in ["N+4", "N+5", "N+6"]]
    state_rows.append({"Month": "Q1 Avg (Jul-Sep 2026)", "Horizon": "Q1", "Weighted_Cow_Rate": round(float(np.mean(q1_rates)), 2), "Delta_vs_Jun26": round(float(np.mean(q1_rates)) - jun_actual, 2)})
    state_rows.append({"Month": "Q2 Avg (Oct-Dec 2026)", "Horizon": "Q2", "Weighted_Cow_Rate": round(float(np.mean(q2_rates)), 2), "Delta_vs_Jun26": round(float(np.mean(q2_rates)) - jun_actual, 2)})
    state_df = pd.DataFrame(state_rows)

    mat = detail_df.pivot(index="Plant", columns="Forecast_Month", values="Pred_Rate").reset_index()
    base_info = detail_df[detail_df["Horizon"] == "N+1"][["Plant", "Plant_Desc", "District", "Region", "Weight_Cow_TS", "Jun_2026_Rate"]]
    mat = base_info.merge(mat, on="Plant", how="left")
    fc_cols = sorted([c for c in mat.columns if c.startswith("2026-")])
    mat["Q1_Avg_Jul_Sep"] = mat[fc_cols[:3]].mean(axis=1).round(2)
    mat["Q2_Avg_Oct_Dec"] = mat[fc_cols[3:6]].mean(axis=1).round(2)
    mat["6M_Avg_Jul_Dec"] = mat[fc_cols].mean(axis=1).round(2)
    mat = mat.sort_values("Weight_Cow_TS", ascending=False)

    closed_df = pd.DataFrame([
        {
            "Plant": p,
            "Plant_Desc": cc_df[cc_df["Plant"] == p]["Plant Desc"].iloc[0],
            "District": cc_df[cc_df["Plant"] == p]["District"].iloc[0],
            "Last_Active_Month": piv_rate[p].dropna().index.max().strftime("%Y-%m"),
            "Status": "Closed / Inactive at Jun 2026 Origin",
        }
        for p in closed
    ])

    print("=== STATE-LEVEL COW MILK FORECAST (KARNATAKA CHILLING CENTRE, JUL-DEC 2026) ===")
    print(state_df.to_string(index=False))
    print("\n=== CHILLING CENTRE FORECAST MATRIX (ACTIVE PLANTS = 2) ===")
    print(mat.to_string(index=False))

    fc_xlsx = config.OUTPUT_DIR / "Final_Forecast_Karnataka_CC_Jul_Dec_2026.xlsx"
    with pd.ExcelWriter(fc_xlsx, engine="openpyxl") as writer:
        state_df.to_excel(writer, sheet_name="State_Summary", index=False)
        mat.to_excel(writer, sheet_name="CC_Forecast_Matrix", index=False)
        detail_df.to_excel(writer, sheet_name="CC_Horizon_Detail", index=False)
        closed_df.to_excel(writer, sheet_name="Closed_Plants_Note", index=False)

    hm_xlsx = config.OUTPUT_DIR / "Horizon_Models_Karnataka_CC_Report.xlsx"
    with pd.ExcelWriter(hm_xlsx, engine="openpyxl") as writer:
        meta_df.to_excel(writer, sheet_name="Model_Metadata", index=False)
        coef_df.to_excel(writer, sheet_name="Horizon_Coefficients", index=False)

    print(f"\nSaved: {fc_xlsx}")
    print(f"Saved: {hm_xlsx}")


if __name__ == "__main__":
    run_final_forecast()
