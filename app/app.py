"""SACCO Early Warning dashboard.

    streamlit run app/app.py                 # full view (named SACCOs)
    streamlit run app/app.py -- --public     # public view: sector figures only, no names

Public mode can also be switched on with the URL ?public=1, which is how to embed it.
Reads the files written by `python -m sacco_ews.model` in outputs/.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sacco_ews.model import LABELS  # noqa: E402

OUT = ROOT / "outputs"
NAVY, GOLD, RED, GREY = "#0B1F3A", "#C9A227", "#B23A48", "#8A94A6"
CLOSE_PTS = 2.0      # compliant but within this many points of the minimum
FALL_PTS = 2.0       # core capital ratio fell by at least this many points in a year
MINIMUMS = {"DT": {"core_capital_to_assets": 10, "core_capital_to_deposits": 8},
            "NWDT": {"core_capital_to_assets": 8, "core_capital_to_deposits": 5}}

st.set_page_config(page_title="SACCO Early Warning", layout="wide")

PUBLIC = "--public" in sys.argv or str(st.query_params.get("public", "0")).lower() in ("1", "true", "yes")


@st.cache_data
def load():
    need = ["scores_latest.csv", "metrics.json", "panel_features.csv", "contributions_latest.csv"]
    if any(not (OUT / f).exists() for f in need):
        return None
    return (pd.read_csv(OUT / "scores_latest.csv"), json.load(open(OUT / "metrics.json")),
            pd.read_csv(OUT / "panel_features.csv"), pd.read_csv(OUT / "contributions_latest.csv"))


def status(r):
    """Rule-based capital status. Transparent: every flag is a published ratio vs the legal minimum."""
    if pd.isna(r["core_capital_to_assets"]):
        return "No capital figure"
    if r["core_capital_to_assets"] < 0:
        return "Negative capital"
    if r["capital_headroom"] < 0:
        return "Below minimum"
    close = r["capital_headroom"] < CLOSE_PTS
    falling = pd.notna(r["d_core_capital_to_assets"]) and r["d_core_capital_to_assets"] <= -FALL_PTS
    if close and falling:
        return "Close and falling"
    if close:
        return "Close to minimum"
    if falling:
        return "Falling fast"
    return "Comfortable"


ORDER = ["Negative capital", "Below minimum", "Close and falling", "Close to minimum",
         "Falling fast", "Comfortable", "No capital figure"]
COLOURS = {"Negative capital": "#7A1F2B", "Below minimum": RED, "Close and falling": "#D9822B",
           "Close to minimum": GOLD, "Falling fast": "#E3B95C", "Comfortable": NAVY, "No capital figure": GREY}

data = load()
if data is None:
    st.error("No model outputs yet. Run `python -m sacco_ews.run` (or `--demo`) first.")
    st.stop()
scores, metrics, panel, contrib = data
year = int(metrics["latest_year"])

panel = panel.copy()
panel["status"] = panel.apply(status, axis=1)
now = panel[panel["year"] == year].copy()

if metrics.get("synthetic_data"):
    st.warning("DEMO MODE: every SACCO and number on this page is synthetic. "
               "Run the pipeline on the SASRA reports to see real results.")

st.title("SACCO capital headroom monitor")
st.caption(f"How far each regulated SACCO's core capital sits above its legal minimum "
           f"(10% of assets for deposit-taking, 8% for non-withdrawable SACCOs). "
           f"Source: SASRA Sacco Supervision Annual Reports, latest data December {year}.")
if PUBLIC:
    st.caption("Public view: sector figures only. This is not a rating of any SACCO.")

tabs = ["Capital headroom monitor", "Trends"] if PUBLIC else \
       ["Capital headroom monitor", "Trends", "SACCO profile", "Experimental: risk model", "Method and limits"]
T = dict(zip(tabs, st.tabs(tabs)))

# ---------------------------------------------------------------- monitor
with T["Capital headroom monitor"]:
    counts = now["status"].value_counts()
    c = st.columns(5)
    c[0].metric("SACCOs in the report", len(now))
    c[1].metric("Below minimum or negative",
                int(counts.get("Below minimum", 0) + counts.get("Negative capital", 0)))
    c[2].metric(f"Compliant, within {CLOSE_PTS:g} pts",
                int(counts.get("Close to minimum", 0) + counts.get("Close and falling", 0)))
    c[3].metric(f"Fell {FALL_PTS:g}+ pts in a year",
                int(counts.get("Falling fast", 0) + counts.get("Close and falling", 0)))
    c[4].metric("No capital figure", int(counts.get("No capital figure", 0)))

    left, right = st.columns([3, 2])
    hist_df = now.dropna(subset=["capital_headroom"])
    fig = px.histogram(hist_df, x=hist_df["capital_headroom"].clip(-15, 40), color="sacco_type",
                       nbins=55, barmode="overlay", opacity=0.75,
                       color_discrete_map={"DT": NAVY, "NWDT": GOLD},
                       labels={"x": "Core capital above (+) or below (−) the minimum, % points",
                               "sacco_type": "Type"})
    fig.add_vrect(x0=0, x1=CLOSE_PTS, fillcolor=GOLD, opacity=0.15, line_width=0)
    fig.add_vline(x=0, line_color=RED, line_dash="dash", annotation_text="Legal minimum")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="SACCOs",
                      title="Capital headroom, all SACCOs (ends clipped at −15 and +40)")
    left.plotly_chart(fig, width="stretch")

    by_type = (now.groupby(["sacco_type", "status"]).size().unstack(fill_value=0)
               .reindex(columns=ORDER, fill_value=0))
    fig_t = go.Figure([go.Bar(name=s, y=by_type.index, x=by_type[s], orientation="h",
                              marker_color=COLOURS[s]) for s in ORDER if by_type[s].sum()])
    fig_t.update_layout(barmode="stack", height=360, margin=dict(l=10, r=10, t=30, b=10),
                        title="Status by SACCO type", legend=dict(orientation="h", y=-0.2))
    right.plotly_chart(fig_t, width="stretch")

    st.markdown(f"**How to read it.** *Close to minimum*: compliant, but less than {CLOSE_PTS:g} points "
                f"of headroom. *Falling fast*: core capital ratio fell {FALL_PTS:g} points or more since "
                f"{year - 1}. In the 2021–2025 backtest, SACCOs that slid below the minimum came from the "
                f"close-to-minimum group; sudden collapses from comfortable levels did not show in the "
                f"previous year's ratios at all.")

    if not PUBLIC:
        st.subheader("SACCOs to look at")
        sel = st.multiselect("Status", ORDER, default=["Close and falling", "Close to minimum", "Falling fast"])
        types = st.multiselect("Type", sorted(now["sacco_type"].dropna().unique()),
                               default=sorted(now["sacco_type"].dropna().unique()))
        view = now[now["status"].isin(sel) & now["sacco_type"].isin(types)].copy()
        view["prev"] = view["core_capital_to_assets"] - view["d_core_capital_to_assets"]
        view = view.sort_values("capital_headroom")
        show = view[["sacco", "sacco_type", "status", "core_capital_to_assets", "capital_headroom",
                     "prev", "d_core_capital_to_assets", "npl_ratio", "total_assets"]].rename(columns={
            "sacco": "SACCO", "sacco_type": "Type", "status": "Status",
            "core_capital_to_assets": f"Core capital / assets % ({year})",
            "capital_headroom": "Headroom (pts)", "prev": f"Core capital / assets % ({year - 1})",
            "d_core_capital_to_assets": "Change (pts)", "npl_ratio": "NPL %",
            "total_assets": "Total assets (KSh m)"})
        st.dataframe(show.round(1), hide_index=True, width="stretch")
        st.caption("Blank cells: the report did not give that figure, or it was too rounded to use.")

# ---------------------------------------------------------------- trends
with T["Trends"]:
    yrs = panel.dropna(subset=["core_capital_to_assets"])
    share = (yrs.assign(below=yrs["capital_headroom"] < 0)
             .groupby(["year", "sacco_type"])["below"].mean().mul(100).reset_index())
    fig = px.line(share, x="year", y="below", color="sacco_type", markers=True,
                  color_discrete_map={"DT": NAVY, "NWDT": GOLD},
                  labels={"below": "% of SACCOs below the minimum", "year": "", "sacco_type": "Type"})
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10),
                      title="Share of SACCOs below the core capital minimum")
    st.plotly_chart(fig, width="stretch")

    med = yrs.groupby(["year", "sacco_type"])["capital_headroom"].median().reset_index()
    fig2 = px.line(med, x="year", y="capital_headroom", color="sacco_type", markers=True,
                   color_discrete_map={"DT": NAVY, "NWDT": GOLD},
                   labels={"capital_headroom": "Median headroom (pts)", "year": "", "sacco_type": "Type"})
    fig2.add_hline(y=0, line_dash="dash", line_color=RED)
    fig2.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), title="Median capital headroom")
    st.plotly_chart(fig2, width="stretch")

    if "target" in panel:
        newd = (panel[(panel["distress"] == 0) & panel["target"].notna()]
                .groupby("year")["target"].agg(["mean", "sum", "count"]).reset_index())
        newd = newd[newd["count"] > 0]
        newd["label"] = newd["year"].astype(int).astype(str) + " → " + (newd["year"].astype(int) + 1).astype(str)
        fig3 = px.bar(newd, x="label", y=newd["mean"] * 100, text=newd["sum"].astype(int),
                      labels={"y": "% of compliant SACCOs", "label": ""})
        fig3.update_traces(marker_color=NAVY, texttemplate="%{text} SACCOs", textposition="outside")
        fig3.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                           title="Compliant SACCOs that fell below the minimum the next year")
        st.plotly_chart(fig3, width="stretch")

# ---------------------------------------------------------------- profile (private only)
if "SACCO profile" in T:
    with T["SACCO profile"]:
        name = st.selectbox("Choose a SACCO", now["sacco"].sort_values())
        row = now[now["sacco"] == name].iloc[0]
        hist = panel[panel["sacco_id"] == row["sacco_id"]].sort_values("year")
        a, b, c = st.columns(3)
        a.metric("Capital status", row["status"])
        a2 = row["capital_headroom"]
        b.metric("Headroom", "n/a" if pd.isna(a2) else f"{a2:+.1f} pts",
                 delta=None if pd.isna(row["d_core_capital_to_assets"])
                 else f"{row['d_core_capital_to_assets']:+.1f} pts on {year - 1}")
        c.metric("Type", row["sacco_type"])
        if str(row.get("distress_reasons", "nan")) != "nan":
            st.info(f"Flagged in {year}: {row['distress_reasons']}")

        metric = st.selectbox("Trend", ["core_capital_to_assets", "core_capital_to_deposits", "npl_ratio",
                                        "external_borrowing_to_assets", "asset_growth", "total_assets"],
                              format_func=lambda k: LABELS.get(k, k.replace("_", " ").capitalize()))
        fig2 = px.line(hist, x="year", y=metric, markers=True)
        fig2.update_traces(line_color=NAVY)
        lim = dict(MINIMUMS.get(str(row["sacco_type"]).upper(), MINIMUMS["DT"]), external_borrowing_to_assets=25)
        if metric in lim:
            fig2.add_hline(y=lim[metric], line_dash="dash", line_color=GOLD, annotation_text="Statutory limit")
        fig2.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10), yaxis_title=LABELS.get(metric, metric))
        st.plotly_chart(fig2, width="stretch")

# ---------------------------------------------------------------- model (private only)
if "Experimental: risk model" in T:
    with T["Experimental: risk model"]:
        champ = metrics["champion"]
        m = metrics["models"][champ]
        st.warning("Experimental. In the 2023–2024 test years only a handful of compliant SACCOs fell below "
                   "the minimum, so no method, including this model, can be shown to beat chance. "
                   "Use the headroom monitor for decisions; treat these scores as research.")
        lo, hi = m["auc_95ci"]
        c = st.columns(4)
        c[0].metric("AUC (out-of-time)", f"{m['auc']:.2f}", help=f"95% CI {lo:.2f}–{hi:.2f}")
        c[1].metric("PR-AUC", f"{m['pr_auc']:.2f}", help=f"Base rate {m['base_rate']:.1%}")
        c[2].metric("Test-year events", int(m.get("events", 0)))
        c[3].metric("Model", champ)
        names = {"logistic": "Logistic regression", "gbm": "Gradient boosting",
                 "headroom_rule": "Simple rule: closeness to capital minimum"}
        rows = [{"Method": names.get(k, k), "AUC": v["auc"],
                 "AUC 95% CI": f"{v['auc_95ci'][0]:.2f}–{v['auc_95ci'][1]:.2f}" if v.get("auc_95ci") else "",
                 "PR-AUC": v["pr_auc"], "Brier": v["brier"], "Events": v["events"], "SACCO-years": v["n"]}
                for k, v in metrics["models"].items()]
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
        st.caption("Each year is predicted using only earlier years. A model is only worth using if it "
                   "clearly beats the simple rule; here the intervals overlap almost entirely.")

        early = scores[scores["risk_band"].isin(["High", "Watch", "Low"])].sort_values("risk", ascending=False)
        show = early[["sacco", "sacco_type", "risk_band", "risk", "top_risk_drivers"]].rename(columns={
            "sacco": "SACCO", "sacco_type": "Type", "risk_band": "Band", "risk": "Model score",
            "top_risk_drivers": "Main drivers"})
        show["Model score"] = 100 * show["Model score"]
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={"Model score": st.column_config.ProgressColumn(
                         format="%.1f%%", min_value=0, max_value=max(5.0, float(show["Model score"].max() or 0)))})

        pick = st.selectbox("Explain a score", early["sacco"])
        sid = scores.loc[scores["sacco"] == pick, "sacco_id"].iloc[0]
        cr = contrib[contrib["sacco_id"] == sid].drop(columns="sacco_id").iloc[0]
        cr = cr[cr.abs() > 1e-6].sort_values(key=abs, ascending=False).head(8)[::-1]
        fig = go.Figure(go.Bar(x=cr.values, y=[LABELS.get(k, k) for k in cr.index], orientation="h",
                               marker_color=[RED if v > 0 else NAVY for v in cr.values]))
        fig.update_layout(title="What moves this score (red raises it)", height=360,
                          margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Contribution (log-odds)")
        st.plotly_chart(fig, width="stretch")
        figs = [p for p in ["roc.png", "calibration.png", "drivers.png"] if (OUT / "figures" / p).exists()]
        for col, p in zip(st.columns(len(figs) or 1), figs):
            col.image(str(OUT / "figures" / p))

if "Method and limits" in T:
    with T["Method and limits"]:
        p = ROOT / "reports" / "method.md"
        st.markdown(p.read_text(encoding="utf-8") if p.exists() else "See README.md.")