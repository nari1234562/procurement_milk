import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

import config


def run_backtest():
    dist_df = pd.read_csv(config.SUMMARY_CSV)
    dist_df["Month"] = pd.to_datetime(dist_df["Month"])
    piv_rate = dist_df.pivot(index="Month", columns="District", values="Rate_Cow")
    piv_vol = dist_df.pivot(index="Month", columns="District", values="Cow_TS_Clean")

    tdf = pd.read_csv(config.TRAIN_TABLE_CSV)
    tdf["origin"] = pd.to_datetime(tdf["origin"])
    tdf["target_month"] = pd.to_datetime(tdf["target_month"])
    c_tdf = tdf[tdf["milk_type"] == "COW"].copy()

    test_origins = [pd.Timestamp(d) for d in config.TEST_ORIGINS]
    a1 = config.MODEL_PARAMS["alpha_q1"]
    a2 = config.MODEL_PARAMS["alpha_q2"]
    rec1 = config.MODEL_PARAMS["recency_q1"]
    rec2 = config.MODEL_PARAMS["recency_q2"]
    s1 = config.MODEL_PARAMS["shrink_q1"]
    s2 = config.MODEL_PARAMS["shrink_q2"]

    horizon_scores = {h: [] for h in range(1, 7)}
    horizon_naive = {h: [] for h in range(1, 7)}
    q1_scores, q1_naive = [], []
    q2_scores, q2_naive = [], []
    origin_rows = []
    all_pred_rows = []

    for o in test_origins:
        ds = c_tdf[c_tdf["origin"] == o]["district"].unique()
        active = [d for d in piv_rate.columns if d in ds and piv_rate.loc[:o, d].iloc[-3:].notna().any()]
        wts = piv_vol.loc[o, active].fillna(1.0).to_dict() if o in piv_vol.index else {d: 1.0 for d in active}
        preds = {}
        h_maes = {}

        for h in range(1, 7):
            h_feats = [f for f in (config.COW_Q1_FEATS if h <= 3 else config.COW_Q2_FEATS) if f in c_tdf.columns]
            train = c_tdf[(c_tdf["horizon"] == h) & (c_tdf["target_month"] <= o) & c_tdf["target"].notna()].copy()
            test = c_tdf[(c_tdf["horizon"] == h) & (c_tdf["origin"] == o) & c_tdf["district"].isin(active)].copy()
            if len(train) < 5 or len(test) == 0:
                continue

            rec = rec1 if h <= 3 else rec2
            if rec is not None:
                age = (o - train["target_month"]).dt.days / 30.4
                sw = np.exp(-np.log(2.0) * age / rec)
            else:
                sw = np.ones(len(train))

            imp = SimpleImputer(strategy="median", keep_empty_features=True)
            scl = StandardScaler()
            X_tr = scl.fit_transform(imp.fit_transform(train[h_feats]))
            X_te = scl.transform(imp.transform(test[h_feats]))
            alpha = a1 if h <= 3 else a2
            factor = s1 if h <= 3 else s2

            p = Ridge(alpha=alpha).fit(X_tr, train["target"], sample_weight=sw).predict(X_te)
            test["pred_delta"] = p * factor
            test["pred_rate"] = test["rate_t"] + test["pred_delta"]
            test["actual_rate"] = test["rate_t"] + test["target"]
            test["abs_err"] = (test["pred_rate"] - test["actual_rate"]).abs()
            test["naive_err"] = (test["rate_t"] - test["actual_rate"]).abs()
            test["weight"] = test["district"].map(lambda d: wts.get(d, 1.0))

            preds[h] = test.set_index("district")
            val = test.dropna(subset=["actual_rate", "pred_rate"])
            if len(val) > 0:
                mae = float(np.average(val["abs_err"], weights=val["weight"]))
                nv = float(np.average(val["naive_err"], weights=val["weight"]))
                horizon_scores[h].append(mae)
                horizon_naive[h].append(nv)
                h_maes[h] = mae

            for _, r in test.iterrows():
                all_pred_rows.append({
                    "Origin": o.strftime("%Y-%m-%d"),
                    "Horizon": f"N+{h}",
                    "Target_Month": r["target_month"].strftime("%Y-%m-%d"),
                    "District": r["district"],
                    "Region": r["region"],
                    "Weight_Cow_TS": round(float(r["weight"]), 2),
                    "Rate_t": round(float(r["rate_t"]), 2),
                    "Pred_Rate": round(float(r["pred_rate"]), 2),
                    "Actual_Rate": round(float(r["actual_rate"]), 2) if pd.notna(r["actual_rate"]) else np.nan,
                    "Abs_Error": round(float(r["abs_err"]), 2) if pd.notna(r["abs_err"]) else np.nan,
                    "Naive_Error": round(float(r["naive_err"]), 2) if pd.notna(r["naive_err"]) else np.nan,
                })

        q1_a, q1_p, q1_n, q1_w = [], [], [], []
        q2_a, q2_p, q2_n, q2_w = [], [], [], []
        for d in active:
            if all(h in preds and d in preds[h].index for h in [1, 2, 3]):
                av = [preds[h].loc[d, "actual_rate"] for h in [1, 2, 3]]
                pv = [preds[h].loc[d, "pred_rate"] for h in [1, 2, 3]]
                nv = [preds[h].loc[d, "rate_t"] for h in [1, 2, 3]]
                if not np.isnan(av).any():
                    q1_a.append(np.mean(av)); q1_p.append(np.mean(pv)); q1_n.append(np.mean(nv)); q1_w.append(wts.get(d, 1.0))
            if all(h in preds and d in preds[h].index for h in [4, 5, 6]):
                av = [preds[h].loc[d, "actual_rate"] for h in [4, 5, 6]]
                pv = [preds[h].loc[d, "pred_rate"] for h in [4, 5, 6]]
                nv = [preds[h].loc[d, "rate_t"] for h in [4, 5, 6]]
                if not np.isnan(av).any():
                    q2_a.append(np.mean(av)); q2_p.append(np.mean(pv)); q2_n.append(np.mean(nv)); q2_w.append(wts.get(d, 1.0))

        q1_m = float(np.average(np.abs(np.array(q1_p) - np.array(q1_a)), weights=q1_w)) if q1_a else np.nan
        q1_nv = float(np.average(np.abs(np.array(q1_n) - np.array(q1_a)), weights=q1_w)) if q1_a else np.nan
        q2_m = float(np.average(np.abs(np.array(q2_p) - np.array(q2_a)), weights=q2_w)) if q2_a else np.nan
        q2_nv = float(np.average(np.abs(np.array(q2_n) - np.array(q2_a)), weights=q2_w)) if q2_a else np.nan

        if not np.isnan(q1_m):
            q1_scores.append(q1_m); q1_naive.append(q1_nv)
        if not np.isnan(q2_m):
            q2_scores.append(q2_m); q2_naive.append(q2_nv)

        origin_rows.append({
            "Origin": o.strftime("%Y-%m"),
            "Active_Districts": len(active),
            "N+1_MAE": round(h_maes.get(1, np.nan), 2),
            "N+2_MAE": round(h_maes.get(2, np.nan), 2),
            "N+3_MAE": round(h_maes.get(3, np.nan), 2),
            "N+4_MAE": round(h_maes.get(4, np.nan), 2),
            "N+5_MAE": round(h_maes.get(5, np.nan), 2),
            "N+6_MAE": round(h_maes.get(6, np.nan), 2),
            "Q1_MAE": round(q1_m, 2) if not np.isnan(q1_m) else np.nan,
            "Q1_Naive": round(q1_nv, 2) if not np.isnan(q1_nv) else np.nan,
            "Q2_MAE": round(q2_m, 2) if not np.isnan(q2_m) else np.nan,
            "Q2_Naive": round(q2_nv, 2) if not np.isnan(q2_nv) else np.nan,
        })

    # Scorecard
    score_rows = []
    for h in range(1, 7):
        m = float(np.mean(horizon_scores[h]))
        nv = float(np.mean(horizon_naive[h]))
        gain = (nv - m) / nv * 100.0
        tgt = config.TARGETS["N+1"] if h == 1 else np.nan
        status = ("PASS" if m <= tgt else "ABOVE TARGET") if h == 1 else "—"
        score_rows.append({
            "Horizon": f"N+{h}",
            "Model_MAE": round(m, 2),
            "Naive_MAE": round(nv, 2),
            "Gain_vs_Naive_Pct": round(gain, 1),
            "CEO_SLA_Target": tgt if not np.isnan(tgt) else "—",
            "Status": status,
        })

    for label, s_list, n_list, tgt in [
        ("Q1 (N+1..N+3)", q1_scores, q1_naive, config.TARGETS["Q1"]),
        ("Q2 (N+4..N+6)", q2_scores, q2_naive, config.TARGETS["Q2"]),
    ]:
        m = float(np.mean(s_list))
        nv = float(np.mean(n_list))
        gain = (nv - m) / nv * 100.0
        score_rows.append({
            "Horizon": label,
            "Model_MAE": round(m, 2),
            "Naive_MAE": round(nv, 2),
            "Gain_vs_Naive_Pct": round(gain, 1),
            "CEO_SLA_Target": tgt,
            "Status": "PASS" if m <= tgt else "ABOVE TARGET",
        })

    score_df = pd.DataFrame(score_rows)
    origin_df = pd.DataFrame(origin_rows)
    preds_df = pd.DataFrame(all_pred_rows)

    # District breakdown
    dist_rows = []
    for d, grp in preds_df.dropna(subset=["Abs_Error"]).groupby("District"):
        n1_g = grp[grp["Horizon"] == "N+1"]
        q1_g = grp[grp["Horizon"].isin(["N+1", "N+2", "N+3"])]
        q2_g = grp[grp["Horizon"].isin(["N+4", "N+5", "N+6"])]
        dist_rows.append({
            "District": d,
            "Region": grp["Region"].iloc[0],
            "Eval_Rows": len(grp),
            "Avg_Weight_Cow_TS": round(float(grp["Weight_Cow_TS"].mean()), 1),
            "N+1_MAE": round(float(n1_g["Abs_Error"].mean()), 2) if len(n1_g) else np.nan,
            "Q1_Avg_Month_MAE": round(float(q1_g["Abs_Error"].mean()), 2) if len(q1_g) else np.nan,
            "Q2_Avg_Month_MAE": round(float(q2_g["Abs_Error"].mean()), 2) if len(q2_g) else np.nan,
            "Overall_MAE": round(float(grp["Abs_Error"].mean()), 2),
            "Overall_Naive_MAE": round(float(grp["Naive_Error"].mean()), 2),
        })
    dist_bk_df = pd.DataFrame(dist_rows).sort_values("Avg_Weight_Cow_TS", ascending=False)

    print("=== 2025 WALK-FORWARD BACKTEST SCORECARD (TAMIL NADU DISTRICT - COW ONLY) ===")
    print(score_df.to_string(index=False))
    print("\n=== ORIGIN BREAKDOWN ===")
    print(origin_df.to_string(index=False))

    out_csv = config.OUTPUT_DIR / "TamilNadu_District_Tuned_Ridge_Results.csv"
    out_xlsx = config.OUTPUT_DIR / "MultiHoldout_Report_TamilNadu_District_Tuned_Ridge.xlsx"
    preds_df.to_csv(out_csv, index=False)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        r_cursor = 0
        for sec_title, sec_df in [
            ("=== 1. SCORECARD ===", score_df),
            ("=== 2. ORIGIN BREAKDOWN ===", origin_df),
            ("=== 3. DISTRICT BREAKDOWN ===", dist_bk_df),
        ]:
            pd.DataFrame([[sec_title]]).to_excel(writer, sheet_name="Summary_and_Batches", startrow=r_cursor, index=False, header=False)
            r_cursor += 1
            sec_df.to_excel(writer, sheet_name="Summary_and_Batches", startrow=r_cursor, index=False)
            r_cursor += len(sec_df) + 3
        preds_df.to_excel(writer, sheet_name="All_Predictions", index=False)
    print(f"\nSaved: {out_csv}")
    print(f"Saved: {out_xlsx}")


if __name__ == "__main__":
    run_backtest()
