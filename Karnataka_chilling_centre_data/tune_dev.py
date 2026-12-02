import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, HuberRegressor

import config


def evaluate_dev_config(c_tdf, piv_rate, piv_vol, alpha_q1, alpha_q2, rec_q1=None, rec_q2=None, mod_type="ridge"):
    dev_origins = [pd.Timestamp(d) for d in config.DEV_ORIGINS]
    n1_list, q1_list, q2_list = [], [], []
    nv_n1, nv_q1, nv_q2 = [], [], []
    origin_rows = []

    for o in dev_origins:
        ps = c_tdf[c_tdf["origin"] == o]["plant"].unique()
        active = [p for p in piv_rate.columns if p in ps and piv_rate.loc[:o, p].iloc[-3:].notna().any()]
        wts = piv_vol.loc[o, active].fillna(1.0).to_dict() if o in piv_vol.index else {p: 1.0 for p in active}
        preds = {}

        for h in range(1, 7):
            h_feats = [f for f in (config.COW_Q1_FEATS if h <= 3 else config.COW_Q2_FEATS) if f in c_tdf.columns]
            train = c_tdf[(c_tdf["horizon"] == h) & (c_tdf["target_month"] <= o) & c_tdf["target"].notna()].copy()
            test = c_tdf[(c_tdf["horizon"] == h) & (c_tdf["origin"] == o) & c_tdf["plant"].isin(active)].copy()
            if len(train) < 5 or len(test) == 0:
                continue

            rec = rec_q1 if h <= 3 else rec_q2
            if rec is not None:
                age = (o - train["target_month"]).dt.days / 30.4
                sw = np.exp(-np.log(2.0) * age / rec)
            else:
                sw = np.ones(len(train))

            imp = SimpleImputer(strategy="median", keep_empty_features=True)
            scl = StandardScaler()
            X_tr = scl.fit_transform(imp.fit_transform(train[h_feats]))
            X_te = scl.transform(imp.transform(test[h_feats]))
            a = alpha_q1 if h <= 3 else alpha_q2

            if mod_type == "ridge":
                p = Ridge(alpha=a).fit(X_tr, train["target"], sample_weight=sw).predict(X_te)
            else:
                p = HuberRegressor(alpha=a * 0.2, epsilon=1.35, max_iter=500).fit(X_tr, train["target"], sample_weight=sw).predict(X_te)

            test["pred_rate"] = test["rate_t"] + p
            test["actual_rate"] = test["rate_t"] + test["target"]
            preds[h] = test.set_index("plant")

            if h == 1:
                val = test.dropna(subset=["actual_rate", "pred_rate"])
                if len(val) > 0:
                    w = [wts.get(pl, 1.0) for pl in val["plant"]]
                    n1_list.append(np.average(np.abs(val["pred_rate"] - val["actual_rate"]), weights=w))
                    nv_n1.append(np.average(np.abs(val["rate_t"] - val["actual_rate"]), weights=w))

        q1_a, q1_p, q1_n, q1_w = [], [], [], []
        q2_a, q2_p, q2_n, q2_w = [], [], [], []
        for pl in active:
            if all(h in preds and pl in preds[h].index for h in [1, 2, 3]):
                av = [preds[h].loc[pl, "actual_rate"] for h in [1, 2, 3]]
                pv = [preds[h].loc[pl, "pred_rate"] for h in [1, 2, 3]]
                nv = [preds[h].loc[pl, "rate_t"] for h in [1, 2, 3]]
                if not np.isnan(av).any():
                    q1_a.append(np.mean(av)); q1_p.append(np.mean(pv)); q1_n.append(np.mean(nv)); q1_w.append(wts.get(pl, 1.0))
            if all(h in preds and pl in preds[h].index for h in [4, 5, 6]):
                av = [preds[h].loc[pl, "actual_rate"] for h in [4, 5, 6]]
                pv = [preds[h].loc[pl, "pred_rate"] for h in [4, 5, 6]]
                nv = [preds[h].loc[pl, "rate_t"] for h in [4, 5, 6]]
                if not np.isnan(av).any():
                    q2_a.append(np.mean(av)); q2_p.append(np.mean(pv)); q2_n.append(np.mean(nv)); q2_w.append(wts.get(pl, 1.0))

        q1_mae = np.average(np.abs(np.array(q1_p) - np.array(q1_a)), weights=q1_w) if q1_a else np.nan
        q1_nv = np.average(np.abs(np.array(q1_n) - np.array(q1_a)), weights=q1_w) if q1_a else np.nan
        q2_mae = np.average(np.abs(np.array(q2_p) - np.array(q2_a)), weights=q2_w) if q2_a else np.nan
        q2_nv = np.average(np.abs(np.array(q2_n) - np.array(q2_a)), weights=q2_w) if q2_a else np.nan

        if not np.isnan(q1_mae): q1_list.append(q1_mae); nv_q1.append(q1_nv)
        if not np.isnan(q2_mae): q2_list.append(q2_mae); nv_q2.append(q2_nv)

        origin_rows.append({
            "Origin": o.strftime("%Y-%m"),
            "Active_Plants": len(active),
            "N+1_MAE": round(n1_list[-1], 2) if n1_list else np.nan,
            "Q1_MAE": round(q1_mae, 2) if not np.isnan(q1_mae) else np.nan,
            "Q2_MAE": round(q2_mae, 2) if not np.isnan(q2_mae) else np.nan,
            "Q1_Naive": round(q1_nv, 2) if not np.isnan(q1_nv) else np.nan,
            "Q2_Naive": round(q2_nv, 2) if not np.isnan(q2_nv) else np.nan,
        })

    return {
        "N+1": round(float(np.mean(n1_list)), 3),
        "Q1": round(float(np.mean(q1_list)), 3),
        "Q2": round(float(np.mean(q2_list)), 3),
        "Naive_N+1": round(float(np.mean(nv_n1)), 3),
        "Naive_Q1": round(float(np.mean(nv_q1)), 3),
        "Naive_Q2": round(float(np.mean(nv_q2)), 3),
        "origins": pd.DataFrame(origin_rows),
    }


def main():
    cc_df = pd.read_csv(config.SUMMARY_CSV)
    cc_df["Month"] = pd.to_datetime(cc_df["Month"])
    piv_rate = cc_df.pivot(index="Month", columns="Plant", values="Rate_Cow")
    piv_vol = cc_df.pivot(index="Month", columns="Plant", values="Cow_TS_Kgs")

    tdf = pd.read_csv(config.TRAIN_TABLE_CSV)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])
    c_tdf = tdf[tdf["milk_type"] == "COW"].copy()

    candidates = [
        ("Ridge (a=60/50, rec=None)", 60.0, 50.0, None, None, "ridge"),
        ("Ridge (a=50/100, rec=None)", 50.0, 100.0, None, None, "ridge"),
        ("Ridge (a=100/100, rec=None)", 100.0, 100.0, None, None, "ridge"),
        ("Ridge (a=100/150, rec=None)", 100.0, 150.0, None, None, "ridge"),
        ("Ridge (a=150/200, rec=None)", 150.0, 200.0, None, None, "ridge"),
        ("Ridge (a=200/200, rec=None)", 200.0, 200.0, None, None, "ridge"),
        ("Ridge (a=100/100, rec=24m)", 100.0, 100.0, 24.0, 24.0, "ridge"),
        ("Huber (a=50/100, rec=None)", 50.0, 100.0, None, None, "huber"),
    ]

    rows = []
    best_origins = None
    for label, a1, a2, r1, r2, mtype in candidates:
        res = evaluate_dev_config(c_tdf, piv_rate, piv_vol, a1, a2, r1, r2, mtype)
        rows.append({
            "Candidate": label,
            "Model": mtype.upper(),
            "Alpha_Q1": a1,
            "Alpha_Q2": a2,
            "Recency": str(r1) if r1 else "None",
            "DEV_N+1_MAE": res["N+1"],
            "DEV_Q1_MAE": res["Q1"],
            "DEV_Q2_MAE": res["Q2"],
            "Naive_N+1": res["Naive_N+1"],
            "Naive_Q1": res["Naive_Q1"],
            "Naive_Q2": res["Naive_Q2"],
        })
        if label == "Ridge (a=60/50, rec=None)":
            best_origins = res["origins"]

    summary_df = pd.DataFrame(rows).sort_values(["DEV_Q1_MAE", "DEV_Q2_MAE"]).reset_index(drop=True)
    print("=== 2024 DEV TUNING SUMMARY (KARNATAKA CHILLING CENTRE - COW ONLY) ===")
    print(summary_df.to_string(index=False))

    cfg_df = pd.DataFrame([
        {"Parameter": k, "Value": str(v)} for k, v in config.MODEL_PARAMS.items()
    ] + [
        {"Parameter": "COW_Q1_FEATS_Count", "Value": str(len(config.COW_Q1_FEATS))},
        {"Parameter": "COW_Q2_FEATS_Count", "Value": str(len(config.COW_Q2_FEATS))},
        {"Parameter": "COW_Q1_FEATS", "Value": ", ".join(config.COW_Q1_FEATS)},
        {"Parameter": "COW_Q2_FEATS", "Value": ", ".join(config.COW_Q2_FEATS)},
    ])

    out_xlsx = config.OUTPUT_DIR / "DEV_Tuning_Report_Karnataka_CC_2024.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="DEV_Summary", index=False)
        best_origins.to_excel(writer, sheet_name="Selected_Origin_Breakdown", index=False)
        cfg_df.to_excel(writer, sheet_name="Selected_Config", index=False)
    print(f"Saved: {out_xlsx}")


if __name__ == "__main__":
    main()
