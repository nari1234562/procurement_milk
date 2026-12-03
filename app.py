from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib
import dashboard_data as dd
if not hasattr(dd, "load_candidate_features"):
    dd = importlib.reload(dd)

st.set_page_config(
    page_title="Dairy Procurement Rate Forecasting — 5-State CEO Dashboard",
    page_icon="🥛",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def build_all_states_summary() -> pd.DataFrame:
    rows = []
    for (state, level), meta in dd.PIPELINES.items():
        bt = dd.load_backtest_summary(state, level)
        fc = dd.load_forecast_bundle(state, level)
        q_df = fc["quarterly"]
        cfg = dd.load_config_module(state, level)
        for mt in meta["milk_types"]:
            hp = dd.get_model_hyperparams(cfg, mt)
            mt_bt = bt[bt["Milk Type"] == mt] if not bt.empty and "Milk Type" in bt.columns else bt
            n1 = mt_bt[mt_bt["Horizon"] == "N+1"]["Model_MAE"].values
            q1 = mt_bt[mt_bt["Horizon"] == "Q1"]["Model_MAE"].values
            q2 = mt_bt[mt_bt["Horizon"] == "Q2"]["Model_MAE"].values
            q1_gain = mt_bt[mt_bt["Horizon"] == "Q1"]["Gain_Pct"].values
            q1_stat = mt_bt[mt_bt["Horizon"] == "Q1"]["Status"].values

            mt_q = q_df[q_df["Milk Type"] == mt] if not q_df.empty and "Milk Type" in q_df.columns else q_df
            q1_fc = mt_q[mt_q["Quarter"].astype(str).str.contains("Q1", na=False)]
            q2_fc = mt_q[mt_q["Quarter"].astype(str).str.contains("Q2", na=False)]

            rows.append({
                "State": state,
                "Level": level,
                "Milk Type": mt,
                "Unit": "Rs/kg TS" if mt == "COW" else "Rs/kg FAT",
                "Alpha (Q1/Q2)": f"{hp['alpha_q1']:.0f}/{hp['alpha_q2']:.0f}",
                "Recency": f"{hp['recency_q1']:.0f}m" if hp["recency_q1"] else "Equal",
                "N+1 MAE": round(float(n1[0]), 2) if len(n1) else np.nan,
                "Q1 MAE": round(float(q1[0]), 2) if len(q1) else np.nan,
                "Q2 MAE": round(float(q2[0]), 2) if len(q2) else np.nan,
                "Q1 Gain vs Naive (%)": round(float(q1_gain[0]), 1) if len(q1_gain) and pd.notna(q1_gain[0]) else np.nan,
                "SLA Status": str(q1_stat[0]) if len(q1_stat) else "—",
                "Jun-26 Base": round(float(q1_fc["Baseline_Jun26"].iloc[0]), 2) if not q1_fc.empty and "Baseline_Jun26" in q1_fc.columns else np.nan,
                "Q1 Fcst (Jul-Sep)": round(float(q1_fc["Forecast_Rate"].iloc[0]), 2) if not q1_fc.empty and "Forecast_Rate" in q1_fc.columns else np.nan,
                "Q2 Fcst (Oct-Dec)": round(float(q2_fc["Forecast_Rate"].iloc[0]), 2) if not q2_fc.empty and "Forecast_Rate" in q2_fc.columns else np.nan,
            })
    return pd.DataFrame(rows)


def get_unit_columns(u_df: pd.DataFrame, level: str) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[str]]:
    cols = {c.lower(): c for c in u_df.columns}
    name_col = None
    for cand in ["plant desc", "plant_desc", "district", "plant"]:
        if cand in cols:
            name_col = cols[cand]
            break
    if level == "District" and "district" in cols:
        name_col = cols["district"]

    h_col = next((c for c in u_df.columns if "horizon" in c.lower()), None)
    m_col = next((c for c in u_df.columns if "month" in c.lower() and "name" not in c.lower() and "origin" not in c.lower()), None)
    r_col = next((c for c in u_df.columns if c.lower() in ("base forecast rate", "forecast rate", "predicted rate", "pred_rate")), None)
    b_col = next((c for c in u_df.columns if any(k in c.lower() for k in ["baseline", "latest observed", "jun-26", "jun_2026"])), None)
    return name_col, h_col, m_col, r_col, b_col


# ---------------- SIDEBAR ----------------
st.sidebar.title("🥛 Procurement Forecasting")
st.sidebar.caption("5-State Chilling Centre & District Executive Dashboard")

states = ["Maharashtra", "Telangana", "Tamil Nadu", "Karnataka", "Andhra Pradesh"]
sel_state = st.sidebar.selectbox("State", states, index=0)
sel_level = st.sidebar.radio("Granularity Level", ["Chilling Centre", "District"], horizontal=True)

meta = dd.PIPELINES[(sel_state, sel_level)]
sel_milk = st.sidebar.radio(
    "Milk Type",
    meta["milk_types"],
    format_func=lambda x: "Cow (Rs/kg TS)" if x == "COW" else "Buffalo (Rs/kg FAT)",
)
if len(meta["milk_types"]) == 1:
    st.sidebar.info(f"{sel_state} is **Cow-only** at Jun-26 origin.")

sel_horizon = st.sidebar.selectbox("Focus Horizon", [f"N+{i}" for i in range(1, 7)], index=0)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Pipeline Notes:**\n{meta['notes']}")

# Load active pipeline data
cfg = dd.load_config_module(sel_state, sel_level)
h_feats_map = dd.get_horizon_features(cfg, sel_milk)
hparams = dd.get_model_hyperparams(cfg, sel_milk)
bt_df = dd.load_backtest_summary(sel_state, sel_level)
fc_bundle = dd.load_forecast_bundle(sel_state, sel_level)
ov_df, wt_df = dd.load_model_explainability(sel_state, sel_level)
dev_dict = dd.load_dev_tuning(sel_state, sel_level)
audit_dict, inv_dict = dd.load_audit_and_inventory(sel_state, sel_level)

# ---------------- HEADER ----------------
st.title("🥛 Milk Procurement Rate Forecasting — 5-State Executive Dashboard")
st.caption(
    f"Active View: **{sel_state}** | **{sel_level} Level** | **{sel_milk}** "
    f"({'Rs/kg TS' if sel_milk == 'COW' else 'Rs/kg FAT'}) | Origin: **Jun 2026** → Horizon: **Jul–Dec 2026**"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Executive Summary (All 5 States)",
    "2. Data, Features & Horizon Rationale",
    "3. Model Spec, DEV & 2025 Backtest",
    "4. Jul–Dec 2026 Forecasts & Drill-Down",
    "5. Price Drivers & Feature Importance",
])

# ==============================================================================
# TAB 1: EXECUTIVE SUMMARY
# ==============================================================================
with tab1:
    all_df = build_all_states_summary()

    # Active Selection KPIs
    bt_mt = bt_df[bt_df["Milk Type"] == sel_milk] if not bt_df.empty and "Milk Type" in bt_df.columns else bt_df
    q_mt = fc_bundle["quarterly"]
    if not q_mt.empty and "Milk Type" in q_mt.columns:
        q_mt = q_mt[q_mt["Milk Type"] == sel_milk]

    n1_mae = bt_mt[bt_mt["Horizon"] == "N+1"]["Model_MAE"].iloc[0] if not bt_mt[bt_mt["Horizon"] == "N+1"].empty else np.nan
    q1_mae = bt_mt[bt_mt["Horizon"] == "Q1"]["Model_MAE"].iloc[0] if not bt_mt[bt_mt["Horizon"] == "Q1"].empty else np.nan
    q2_mae = bt_mt[bt_mt["Horizon"] == "Q2"]["Model_MAE"].iloc[0] if not bt_mt[bt_mt["Horizon"] == "Q2"].empty else np.nan
    q1_gain = bt_mt[bt_mt["Horizon"] == "Q1"]["Gain_Pct"].iloc[0] if not bt_mt[bt_mt["Horizon"] == "Q1"].empty else np.nan

    q1_rate = q_mt[q_mt["Quarter"].astype(str).str.contains("Q1", na=False)]["Forecast_Rate"].iloc[0] if not q_mt.empty else np.nan
    q2_rate = q_mt[q_mt["Quarter"].astype(str).str.contains("Q2", na=False)]["Forecast_Rate"].iloc[0] if not q_mt.empty else np.nan
    base_rate = q_mt["Baseline_Jun26"].iloc[0] if not q_mt.empty and "Baseline_Jun26" in q_mt.columns else np.nan

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("2025 N+1 MAE", f"₹{n1_mae:.2f}" if pd.notna(n1_mae) else "—")
    c2.metric("2025 Q1 MAE", f"₹{q1_mae:.2f}" if pd.notna(q1_mae) else "—", f"+{q1_gain:.1f}% vs Naive" if pd.notna(q1_gain) else None)
    c3.metric("2025 Q2 MAE", f"₹{q2_mae:.2f}" if pd.notna(q2_mae) else "—")
    c4.metric("Q1 Jul–Sep 2026", f"₹{q1_rate:.2f}" if pd.notna(q1_rate) else "—", f"{q1_rate - base_rate:+.2f} vs Jun-26" if pd.notna(q1_rate) and pd.notna(base_rate) else None)
    c5.metric("Q2 Oct–Dec 2026", f"₹{q2_rate:.2f}" if pd.notna(q2_rate) else "—", f"{q2_rate - base_rate:+.2f} vs Jun-26" if pd.notna(q2_rate) and pd.notna(base_rate) else None)

    milk_label = "Cow (Rs/kg TS)" if sel_milk == "COW" else "Buffalo (Rs/kg FAT)"
    milk_all = all_df[all_df["Milk Type"] == sel_milk].copy()
    milk_all["Pipeline"] = milk_all["State"] + " (" + milk_all["Level"].str.replace("Chilling Centre", "CC").str.replace("District", "Dist") + ")"

    st.subheader(f"Cross-State 2025 Backtest Accuracy — {milk_label}")
    fig_mae = go.Figure()
    if sel_milk == "COW":
        fig_mae.add_trace(go.Bar(name="Q1 MAE (Target ≤ 5)", x=milk_all["Pipeline"], y=milk_all["Q1 MAE"], marker_color="#2563eb"))
        fig_mae.add_trace(go.Bar(name="Q2 MAE (Target ≤ 8)", x=milk_all["Pipeline"], y=milk_all["Q2 MAE"], marker_color="#0ea5e9"))
        fig_mae.add_hline(y=5.0, line_dash="dash", line_color="#16a34a", annotation_text="Q1 SLA (₹5.0)")
        fig_mae.add_hline(y=8.0, line_dash="dot", line_color="#dc2626", annotation_text="Q2 SLA (₹8.0)")
        fig_mae.update_layout(title="Cow (Rs/kg TS) — Q1 & Q2 Weighted MAE across All 5 States", barmode="group", height=380, xaxis_tickangle=-25)
    else:
        fig_mae.add_trace(go.Bar(name="Q1 MAE", x=milk_all["Pipeline"], y=milk_all["Q1 MAE"], marker_color="#7c3aed"))
        fig_mae.add_trace(go.Bar(name="Q2 MAE", x=milk_all["Pipeline"], y=milk_all["Q2 MAE"], marker_color="#c084fc"))
        fig_mae.update_layout(title="Buffalo (Rs/kg FAT) — Q1 & Q2 Weighted MAE (MH, TS, AP)", barmode="group", height=380, xaxis_tickangle=-25)
    st.plotly_chart(fig_mae, use_container_width=True)

    st.subheader(f"Master 5-State Scorecard & Jul–Dec 2026 Forecast Table — {milk_label}")
    st.dataframe(milk_all.drop(columns=["Pipeline"]), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: DATA, AUDIT & FEATURE ARCHITECTURE
# ==============================================================================
with tab2:
    st.subheader(f"Data & Feature Architecture — {sel_state} ({sel_level}, {sel_milk})")
    st.info(
        "**Model vs ARIMAX Clarification:** All 10 pipelines use **Ridge Regression** (`SimpleImputer(median)` → `StandardScaler` → `Ridge`), "
        "**not** a statistical `ARIMA/SARIMAX` estimator. However, the engineered features implement an **ARIMAX-style time-series decomposition** "
        "(autoregressive lagged price differences + exogenous macro/weather/retail drivers + Fourier seasonality)."
    )

    # Total Engineered vs Active Selected vs Excluded
    cand_feats = dd.load_candidate_features(sel_state, sel_level)
    all_used = sorted({f for flist in h_feats_map.values() for f in flist})
    excluded_feats = sorted(set(cand_feats) - set(all_used))

    st.markdown("### Why Only Selected Features Are Used (Engineered vs Active vs Pruned)")
    p1, p2, p3 = st.columns(3)
    p1.metric("Total Engineered in Training Table", len(cand_feats) if cand_feats else len(all_used))
    p2.metric("Active Selected in Model", len(all_used))
    p3.metric("Pruned / Excluded", len(excluded_feats))
    st.info(dd.STATE_PRUNING_RATIONALE.get((sel_state, sel_level), "Pruned via DEV ablation to reduce multicollinearity and overfitting."))
    if excluded_feats:
        with st.expander(f"View All {len(excluded_feats)} Pruned / Excluded Candidate Features"):
            st.write(", ".join(f"`{f}`" for f in excluded_feats))

    # Feature classification table for selected pipeline (Internal vs External vs Created)
    internal_prefixes = ("diff", "st_diff", "dist_diff", "reg_diff", "spread_", "ema6_", "price_accel", "volatility_", "ly_", "vol_", "mcc_", "buffalo_share")
    external_prefixes = ("feed_", "maize_", "smp_", "ghee_", "butter_", "cpi_", "crude_", "nielsen_", "avg_temp", "thi", "tn_rainfall")

    def classify_source(feat: str) -> str:
        if feat.startswith(internal_prefixes):
            return "Internal (Procurement Rate & Volume)"
        if feat.startswith(external_prefixes):
            return "External (Feed, Dairy, Macro, Weather, Retail)"
        return "Created (Margin, Seasonality & Regimes)"

    all_used = sorted({f for flist in h_feats_map.values() for f in flist})
    feat_rows = []
    for f in all_used:
        _, desc = dd.FEATURE_CATALOG.get(f, ("Created / Engineered", "Domain-specific feature"))
        src = classify_source(f)
        row = {"Feature": f, "Source Group": src, "Description": desc}
        for h in range(1, 7):
            row[f"N+{h}"] = "✓" if f in h_feats_map[h] else "—"
        feat_rows.append(row)
    feat_df = pd.DataFrame(feat_rows)

    src_counts = feat_df["Source Group"].value_counts()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Unique Features Used", len(all_used))
    k2.metric("Internal Rate & Volume", int(src_counts.get("Internal (Procurement Rate & Volume)", 0)))
    k3.metric("External Drivers", int(src_counts.get("External (Feed, Dairy, Macro, Weather, Retail)", 0)))
    k4.metric("Created (Margin/Season/Regime)", int(src_counts.get("Created (Margin, Seasonality & Regimes)", 0)))

    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("**1. Internal Data We Had**")
        st.caption(", ".join(feat_df[feat_df["Source Group"].str.startswith("Internal")]["Feature"].tolist()) or "Rate & Volume lags")
    with s2:
        st.markdown("**2. External Data We Merged**")
        st.caption(", ".join(feat_df[feat_df["Source Group"].str.startswith("External")]["Feature"].tolist()) or "None")
    with s3:
        st.markdown("**3. Created / Engineered Features**")
        st.caption(", ".join(feat_df[feat_df["Source Group"].str.startswith("Created")]["Feature"].tolist()) or "None")

    # Horizon feature counts & why those features
    st.markdown("### Why Each Horizon Uses Its Exact Feature Set")
    h_count_df = pd.DataFrame([
        {"Horizon": f"N+{h}", "Feature Count": len(h_feats_map[h])}
        for h in range(1, 7)
    ])
    c_chart, c_text = st.columns([1, 2])
    fig_hc = px.bar(h_count_df, x="Horizon", y="Feature Count", text="Feature Count", color_discrete_sequence=["#0284c7"], title="Active Features per Horizon")
    fig_hc.update_layout(height=300)
    c_chart.plotly_chart(fig_hc, use_container_width=True)
    c_chart.dataframe(h_count_df.set_index("Horizon").T, use_container_width=True)

    with c_text:
        for h in range(1, 7):
            prev = h_feats_map[h - 1] if h > 1 else None
            st.markdown(dd.explain_horizon_selection(sel_state, sel_level, h, h_feats_map[h], prev))

    st.markdown("### Feature Matrix Across Horizons (Internal vs External vs Created/ARIMAX)")
    st.dataframe(feat_df, use_container_width=True, hide_index=True)

    # Data Quality Audit & Inventory if available
    if audit_dict or inv_dict:
        st.markdown("### Data Quality Audit & Feature Inventory (From Pipeline Excel Reports)")
        aud_col, inv_col = st.columns(2)
        if audit_dict:
            with aud_col:
                st.write("**Data Quality & Issues Solved**")
                first_aud = next(iter(audit_dict.values()))
                st.dataframe(first_aud, use_container_width=True, hide_index=True)
        if inv_dict:
            with inv_col:
                st.write("**Feature Inventory**")
                first_inv = next(iter(inv_dict.values()))
                st.dataframe(first_inv, use_container_width=True, hide_index=True)
    else:
        st.markdown(
            "**Data Quality Fixes Applied (Maharashtra):** Aggregated 78,125 raw MCC rows → 1,449 plant-months; "
            "converted `<= 0` `TS Kgs` / `FAT Kgs` / `Base Price` to `NaN` before rate division; "
            "applied zero-leakage cumulative Cow vs Buffalo classification; and used volume-weighted state benchmarks."
        )

# ==============================================================================
# TAB 3: MODEL SPEC, DEV TUNING & 2025 BACKTEST
# ==============================================================================
with tab3:
    st.subheader(f"Model Specification & Validation — {sel_state} ({sel_level}, {sel_milk})")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Algorithm", "Ridge Regression")
    m2.metric("Alpha (Q1 / Q2)", f"{hparams['alpha_q1']:.0f} / {hparams['alpha_q2']:.0f}")
    m3.metric("Recency Half-Life", f"{hparams['recency_q1']:.0f}m" if hparams["recency_q1"] else "Equal Weights")
    m4.metric("Preprocessing", "Median Impute + StdScaler")

    if not bt_mt.empty:
        fig_bt = go.Figure()
        fig_bt.add_trace(go.Bar(name="Tuned Ridge MAE", x=bt_mt["Horizon"], y=bt_mt["Model_MAE"], marker_color="#16a34a"))
        if "Naive_MAE" in bt_mt.columns:
            fig_bt.add_trace(go.Bar(name="Naive (Repeat) MAE", x=bt_mt["Horizon"], y=bt_mt["Naive_MAE"], marker_color="#94a3b8"))
        fig_bt.update_layout(title="2025 Walk-Forward Backtest: Tuned Ridge vs Naive Baseline", barmode="group", height=380, yaxis_title="Weighted MAE (Rs)")
        st.plotly_chart(fig_bt, use_container_width=True)
        st.dataframe(bt_mt, use_container_width=True, hide_index=True)

    st.markdown("### 2024 DEV Window Tuning Results (Zero-Leakage Parameter Selection)")
    dev_sheet_name = next((s for s in dev_dict.keys() if sel_milk.lower() in s.lower() or "summary" in s.lower() or "locked" in s.lower()), list(dev_dict.keys())[0])
    st.caption(f"Showing sheet: `{dev_sheet_name}`")
    st.dataframe(dev_dict[dev_sheet_name].head(15), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 4: JUL-DEC 2026 FORECASTS & DRILL-DOWN
# ==============================================================================
with tab4:
    st.subheader(f"Jul–Dec 2026 Production Forecasts — {sel_state} ({sel_level}, {sel_milk})")

    m_df = fc_bundle["monthly"]
    if not m_df.empty and "Milk Type" in m_df.columns:
        m_mt = m_df[m_df["Milk Type"] == sel_milk].copy()
    else:
        m_mt = pd.DataFrame()

    u_df = fc_bundle["unit"]
    u_mt = u_df[u_df["Milk Type"] == sel_milk].copy() if not u_df.empty and "Milk Type" in u_df.columns else u_df.copy()
    name_col, h_col, m_col, r_col, b_col = get_unit_columns(u_mt, sel_level)

    # Fallback: build state monthly curve from unit forecasts (e.g. Telangana)
    if m_mt.empty and not u_mt.empty and h_col and r_col:
        grp_col = m_col if m_col else h_col
        m_mt = u_mt.groupby(grp_col, as_index=False).agg(Forecast_Rate=(r_col, "mean"))
        m_mt = m_mt.rename(columns={grp_col: "Target_Month"})
        if b_col:
            m_mt["Baseline_Jun26"] = float(u_mt[b_col].mean())

    if not m_mt.empty and "Forecast_Rate" in m_mt.columns:
        fig_fc = go.Figure()
        x_vals = m_mt["Target_Month"].astype(str)
        fig_fc.add_trace(go.Scatter(x=x_vals, y=m_mt["Forecast_Rate"], mode="lines+markers+text", text=m_mt["Forecast_Rate"].round(2), textposition="top center", name="Forecast Rate", line=dict(color="#2563eb", width=3)))
        if "Baseline_Jun26" in m_mt.columns and pd.notna(m_mt["Baseline_Jun26"].iloc[0]):
            fig_fc.add_hline(y=float(m_mt["Baseline_Jun26"].iloc[0]), line_dash="dash", line_color="#64748b", annotation_text="Jun-26 Baseline")
        fig_fc.update_layout(title=f"{sel_state} ({sel_level}) — Monthly Forecast Trajectory (Jul–Dec 2026)", height=380, yaxis_title="Rate (Rs)")
        st.plotly_chart(fig_fc, use_container_width=True)

    def drop_ci_and_vol(df_in: pd.DataFrame) -> pd.DataFrame:
        if df_in.empty:
            return df_in
        drop_kw = ("lower", "upper", "margin", "confidence", "weight", "volume")
        keep_cols = [c for c in df_in.columns if not any(k in c.lower() for k in drop_kw)]
        return df_in[keep_cols]

    st.markdown("### Quarterly Summary")
    q_clean = drop_ci_and_vol(q_mt if not q_mt.empty else fc_bundle["quarterly"])
    st.dataframe(q_clean, use_container_width=True, hide_index=True)

    # 5-Year Historical Weather Scenarios (when available, e.g. Maharashtra CC & District)
    w_scen_raw = fc_bundle.get("raw_sheets", {}).get("Weather_Scenarios")
    if w_scen_raw is not None and not w_scen_raw.empty:
        w_scen = w_scen_raw[w_scen_raw["Milk Type"].astype(str).str.upper() == sel_milk].copy()
        if not w_scen.empty:
            st.markdown("### 🌦️ 5-Year Historical Weather Scenarios (Jul–Dec 2026)")
            st.caption("Uses the last 5 years of historical weather (2021–2025): **5-Yr Avg Weather** is the exact same main forecast shown above, with **Lower Band (Cool/Wet)** and **Upper Band (Heat/Dry Stress)** showing weather sensitivity around it.")
            fig_ws = go.Figure()
            fig_ws.add_trace(go.Scatter(x=w_scen["Target Month"], y=w_scen["Forecast (Upper Band - Heat/Dry)"], mode="lines+markers", name="Upper Band (Heat/Dry Stress)", line=dict(color="#dc2626", dash="dash")))
            fig_ws.add_trace(go.Scatter(x=w_scen["Target Month"], y=w_scen["Forecast (5-Yr Avg Weather)"], mode="lines+markers", name="5-Yr Avg Weather (Normal)", line=dict(color="#2563eb", width=3)))
            fig_ws.add_trace(go.Scatter(x=w_scen["Target Month"], y=w_scen["Forecast (Lower Band - Cool/Wet)"], mode="lines+markers", name="Lower Band (Cool/Wet)", line=dict(color="#16a34a", dash="dash")))
            unit_lbl = "Rs/kg TS" if sel_milk == "COW" else "Rs/kg FAT"
            fig_ws.update_layout(title=f"Weather Scenario Sensitivity ({sel_state} {sel_level} {sel_milk})", height=350, yaxis_title=unit_lbl)
            st.plotly_chart(fig_ws, use_container_width=True)
            st.dataframe(w_scen, use_container_width=True, hide_index=True)

    # Plain-English Driver Explanation for Why Forecast is Increasing / Decreasing
    st.markdown("### Why Is the Forecasted Price Increasing or Decreasing?")
    ov_fc = ov_df[ov_df["Milk Type"] == sel_milk].copy() if not ov_df.empty and "Milk Type" in ov_df.columns else ov_df.copy()
    wt_fc = wt_df[wt_df["Milk Type"] == sel_milk].copy() if not wt_df.empty and "Milk Type" in wt_df.columns else wt_df.copy()
    q_show = q_clean
    if not q_show.empty and "Quarter" in q_show.columns and "Delta" in q_show.columns:
        q1_r = q_show[q_show["Quarter"].astype(str).str.contains("Q1", na=False)]
        q2_r = q_show[q_show["Quarter"].astype(str).str.contains("Q2", na=False)]
        d1 = float(q1_r["Delta"].iloc[0]) if not q1_r.empty and pd.notna(q1_r["Delta"].iloc[0]) else 0.0
        d2 = float(q2_r["Delta"].iloc[0]) if not q2_r.empty and pd.notna(q2_r["Delta"].iloc[0]) else 0.0
        dir1 = "Increasing" if d1 >= 0 else "Decreasing"
        dir2 = "Increasing" if d2 >= 0 else "Decreasing"
        msg_lines = [
            f"- **Q1 (Jul–Sep 2026): {dir1} (`{d1:+.2f}` vs Jun-26)**",
            f"- **Q2 (Oct–Dec 2026): {dir2} (`{d2:+.2f}` vs Jun-26)**",
        ]
        if not wt_fc.empty and "Weight" in wt_fc.columns:
            h_col_w = next((c for c in wt_fc.columns if "horizon" in c.lower()), None)
            f_col_w = next((c for c in wt_fc.columns if "feature" in c.lower()), None)
            if h_col_w and f_col_w:
                q1_w = wt_fc[wt_fc[h_col_w].isin(["N+1", "N+2", "N+3"])].groupby(f_col_w)["Weight"].mean()
                q2_w = wt_fc[wt_fc[h_col_w].isin(["N+4", "N+5", "N+6"])].groupby(f_col_w)["Weight"].mean()
                q1_pos = [f"`{f}` ({v:+.2f})" for f, v in q1_w.nlargest(3).items() if v > 0]
                q1_neg = [f"`{f}` ({v:+.2f})" for f, v in q1_w.nsmallest(3).items() if v < 0]
                q2_pos = [f"`{f}` ({v:+.2f})" for f, v in q2_w.nlargest(3).items() if v > 0]
                q2_neg = [f"`{f}` ({v:+.2f})" for f, v in q2_w.nsmallest(3).items() if v < 0]
                msg_lines.append(f"- **Q1 Key Upward Drivers (+):** {', '.join(q1_pos) if q1_pos else 'None'} | **Downward (-):** {', '.join(q1_neg) if q1_neg else 'None'}")
                msg_lines.append(f"- **Q2 Key Upward Drivers (+):** {', '.join(q2_pos) if q2_pos else 'None'} | **Downward (-):** {', '.join(q2_neg) if q2_neg else 'None'}")
        elif not ov_fc.empty:
            drv_cols = [c for c in ov_fc.columns if "driver" in c.lower()]
            if drv_cols:
                top_str = " | ".join(f"{c}: `{ov_fc[c].iloc[0]}`" for c in drv_cols[:3])
                msg_lines.append(f"- **Key Model Drivers:** {top_str}")
        st.info("\n".join(msg_lines))

    with st.expander("📌 Methodology & Forecast Assumptions Disclosure (CEO Defense Notes)", expanded=False):
        st.markdown(
            """
            * **Zero-Leakage Parameter Selection:** All hyperparameters (`alpha`, `recency`) are locked strictly on the **2024 DEV window** before evaluating **2025 out-of-sample** holdouts.
            * **Benchmark Framing (`N+1` & Buffalo):** `N+1` is benchmarked against Naive Repeat, Rolling 3M, and Rolling 6M baselines; contractual SLA focus is on **Cow Q1 (`≤ 5.0`)** and **Cow Q2 (`≤ 8.0`)**. Buffalo (`Rs/kg FAT`) has smaller sample sizes and no contractual SLA target.
            * **No-Shock Regime Assumption (Jul–Dec 2026):** `govt_subsidy_active = 0`, `run_up_share = 0`, and `crash_share = 0` across forecast months (assumes normal commercial dynamics with no new subsidy or structural crash).
            """
        )

    st.markdown(f"### {sel_level}-Level Drill-Down")
    if not u_mt.empty and name_col:
        units = sorted(u_mt[name_col].dropna().astype(str).unique())
        sel_unit = st.selectbox(f"Select {sel_level}", ["All Units"] + units)
        u_show = u_mt if sel_unit == "All Units" else u_mt[u_mt[name_col].astype(str) == sel_unit]
        if sel_unit != "All Units" and m_col and r_col:
            fig_u = px.line(u_show, x=m_col, y=r_col, markers=True, title=f"{sel_unit} — 6-Month Rate Trajectory")
            st.plotly_chart(fig_u, use_container_width=True)
        u_clean = drop_ci_and_vol(u_show)
        st.dataframe(u_clean, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Filtered Forecasts (CSV)",
            u_clean.to_csv(index=False).encode("utf-8"),
            file_name=f"{sel_state}_{sel_level}_{sel_milk}_Jul_Dec_2026.csv".replace(" ", "_"),
            mime="text/csv",
        )

# ==============================================================================
# TAB 5: PRICE DRIVERS & FEATURE IMPORTANCE
# ==============================================================================
with tab5:
    st.subheader(f"Price Drivers & Feature Importance — {sel_state} ({sel_level}, {sel_milk}, {sel_horizon})")

    ov_mt = ov_df[ov_df["Milk Type"] == sel_milk].copy() if not ov_df.empty and "Milk Type" in ov_df.columns else ov_df.copy()
    wt_mt = wt_df[wt_df["Milk Type"] == sel_milk].copy() if not wt_df.empty and "Milk Type" in wt_df.columns else wt_df.copy()

    r2_df = pd.DataFrame()
    try:
        bt_path = dd.PIPELINES[(sel_state, sel_level)]["dir"] / dd.PIPELINES[(sel_state, sel_level)]["backtest_report"]
        if bt_path.exists():
            hd = pd.read_excel(bt_path, sheet_name="Holdout_Forecast_vs_Actual")
            if "Milk Type" in hd.columns:
                hd = hd[hd["Milk Type"].str.upper() == sel_milk.upper()]
            if not hd.empty and "Actual" in hd.columns and "Model Forecast" in hd.columns and "Horizon" in hd.columns:
                rows_r2 = []
                for h in ["N+1", "N+2", "N+3", "N+4", "N+5", "N+6"]:
                    g = hd[hd["Horizon"] == h].dropna(subset=["Actual", "Model Forecast"])
                    if len(g) >= 2:
                        ss_res = ((g["Actual"] - g["Model Forecast"]) ** 2).sum()
                        ss_tot = ((g["Actual"] - g["Actual"].mean()) ** 2).sum()
                        r2_val = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
                        rows_r2.append({"Horizon": h, "R-Squared": round(float(r2_val), 3)})
                r2_df = pd.DataFrame(rows_r2)
    except Exception:
        r2_df = pd.DataFrame()

    if not r2_df.empty:
        fig_r2 = px.bar(r2_df, x="Horizon", y="R-Squared", text=r2_df["R-Squared"].round(3), title="Model Explanatory Power (R² on Actual vs Forecast Price) by Horizon", color_discrete_sequence=["#0d9488"])
        fig_r2.update_layout(height=300, yaxis_range=[min(0, float(r2_df["R-Squared"].min()) - 0.1), 1])
        st.plotly_chart(fig_r2, use_container_width=True)
    else:
        r2_col = next((c for c in ov_mt.columns if "r-squared" in c.lower() or "r2" in c.lower()), None)
        h_ov_col = next((c for c in ov_mt.columns if "horizon" in c.lower()), None)
        if r2_col and h_ov_col and not ov_mt.empty:
            fig_r2 = px.bar(ov_mt, x=h_ov_col, y=r2_col, text=ov_mt[r2_col].round(3), title="Model Explanatory Power (R² on Price Change Δ) by Horizon", color_discrete_sequence=["#0d9488"])
            fig_r2.update_layout(height=300, yaxis_range=[0, 1])
            st.plotly_chart(fig_r2, use_container_width=True)

    if not wt_mt.empty and "Weight" in wt_mt.columns:
        h_wt_col = next((c for c in wt_mt.columns if "horizon" in c.lower()), None)
        f_wt_col = next((c for c in wt_mt.columns if "feature" in c.lower()), None)
        wt_h = wt_mt[wt_mt[h_wt_col].astype(str) == sel_horizon].copy() if h_wt_col else wt_mt.copy()
        wt_h["AbsWeight"] = wt_h["Weight"].abs()
        wt_top = wt_h.sort_values("AbsWeight", ascending=False).head(15).sort_values("Weight")

        colors = ["#16a34a" if w >= 0 else "#dc2626" for w in wt_top["Weight"]]
        fig_drv = go.Figure(go.Bar(
            x=wt_top["Weight"],
            y=wt_top[f_wt_col],
            orientation="h",
            marker_color=colors,
            text=[f"{w:+.2f}" for w in wt_top["Weight"]],
            textposition="outside",
        ))
        fig_drv.update_layout(
            title=f"Top 15 Price Drivers for {sel_horizon} (Standardized Beta Weights: Green = Upward, Red = Downward)",
            height=460,
            xaxis_title="Standardized Beta Weight",
        )
        st.plotly_chart(fig_drv, use_container_width=True)

        # Explain why each top feature matters
        why_rows = []
        for _, r in wt_top.sort_values("AbsWeight", ascending=False).iterrows():
            fname = str(r[f_wt_col])
            wval = float(r["Weight"])
            fcat, fdesc = dd.FEATURE_CATALOG.get(fname, ("Engineered", "State-specific driver"))
            why_rows.append({
                "Feature": fname,
                "Category": fcat,
                "Std Beta Weight": round(wval, 3),
                "Effect": "Upward (+)" if wval >= 0 else "Downward (-)",
                "Why It Matters": fdesc,
            })
        st.markdown(f"#### Why These Features Drive {sel_horizon} ({sel_state} {sel_level} {sel_milk})")
        st.dataframe(pd.DataFrame(why_rows), use_container_width=True, hide_index=True)

        # Heatmap across N+1..N+6
        if h_wt_col and f_wt_col:
            top_feats = wt_mt.assign(Abs=wt_mt["Weight"].abs()).groupby(f_wt_col)["Abs"].max().nlargest(12).index.tolist()
            piv = wt_mt[wt_mt[f_wt_col].isin(top_feats)].pivot_table(index=f_wt_col, columns=h_wt_col, values="Weight", aggfunc="first")
            fig_hm = px.imshow(piv, color_continuous_scale="RdBu", color_continuous_midpoint=0, aspect="auto", title="Top Driver Weights Across Horizons (N+1 to N+6)")
            fig_hm.update_layout(height=400)
            st.plotly_chart(fig_hm, use_container_width=True)
    else:
        st.info("Showing Top 3 Drivers per Horizon from `Horizon_Models_*_Report.xlsx`:")

    if not ov_mt.empty:
        st.markdown("### Horizon Model Specifications & Top Drivers")
        st.dataframe(ov_mt, use_container_width=True, hide_index=True)
