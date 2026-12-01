"""Step 4: train, backtest out-of-time, explain, and score the latest year.

    python -m sacco_ews.model            # uses data/processed/panel.csv
    python -m sacco_ews.model --demo     # uses the synthetic demo panel

Backtest: for each year Y, train on years before Y and test on Y. This is the honest
test for an early-warning model, because it only ever uses the past to predict the future.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import add_distress, add_features, feature_list, load_model_config
from .paths import DEMO_PANEL, FIGURES, OUTPUTS, PANEL, ensure_dirs

warnings.filterwarnings("ignore", category=UserWarning)

LABELS = {
    "log_assets": "Size (log total assets)", "asset_growth": "Asset growth %",
    "deposit_growth": "Deposit growth %", "loan_growth": "Loan growth %",
    "loans_to_deposits": "Loans / deposits %", "loans_to_assets": "Loans / assets %",
    "deposits_to_assets": "Deposits / assets %", "income_to_assets": "Income / assets %",
    "core_capital_to_assets": "Core capital / assets %",
    "core_capital_to_deposits": "Core capital / deposits %",
    "retained_earnings_to_core_capital": "Retained earnings / core capital %",
    "income_growth": "Income growth %", "capital_headroom": "Core capital above minimum (pts)",
    "institutional_capital_to_assets": "Institutional capital / assets %",
    "liquidity_ratio": "Liquidity ratio %", "npl_ratio": "NPL ratio %",
    "external_borrowing_to_assets": "External borrowing / assets %",
    "d_core_capital_to_assets": "Change in core capital ratio",
"d_npl_ratio": "Change in NPL ratio",
    "size_rank_pct": "Size rank (percentile)", "d_size_rank_pct": "Change in size rank",
    "is_nwdt": "Non-withdrawable (NWDT) SACCO", "breach_count_now": "Ratio breaches this year",
    "headroom_rule": "Simple rule: closeness to the core capital minimum",
}


def make_models(random_state: int) -> dict:
    return {
        "logistic": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=0.5, max_iter=2000)),
        "gbm": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20,
            l2_regularization=1.0, random_state=random_state),
    }


def top_decile_capture(y, p) -> float:
    """Share of all distress cases found in the riskiest 10% of SACCOs."""
    y, p = np.asarray(y), np.asarray(p)
    if y.sum() == 0:
        return np.nan
    k = max(1, int(np.ceil(0.1 * len(p))))
    return float(y[np.argsort(-p)[:k]].sum() / y.sum())


def score(y, p) -> dict:
    y = np.asarray(y)
    ok = 0 < y.sum() < len(y)
    return {
        "n": int(len(y)), "events": int(y.sum()), "base_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)) if ok else None,
        "pr_auc": float(average_precision_score(y, p)) if ok else None,
        "brier": float(brier_score_loss(y, p)),
        "top_decile_capture": top_decile_capture(y, p),
    }


def bootstrap_auc(y, p, n: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(roc_auc_score(y[i], p[i]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def usable(train: pd.DataFrame, feats: list[str]) -> list[str]:
    """Features with at least two distinct values in this training set (empty columns break the models)."""
    return [f for f in feats if train[f].notna().sum() >= 5 and train[f].nunique(dropna=True) > 1]


def backtest(df, feats, cfg) -> pd.DataFrame:
    val = cfg.get("validation", {})
    lab = df[df["target"].notna()]
    years = sorted(lab["year"].unique())
    preds = []
    for y in years[val.get("min_train_years", 2):]:
        train, test = lab[lab["year"] < y], lab[lab["year"] == y]
        if train["target"].sum() < 5 or test.empty:
            continue
        fold = usable(train, feats)
        for name, m in make_models(val.get("random_state", 42)).items():
            m.fit(train[fold], train["target"].astype(int))
            p = m.predict_proba(test[fold])[:, 1]
            preds.append(pd.DataFrame({"sacco_id": test["sacco_id"], "sacco": test["sacco"],
                                       "year": y, "model": name, "target": test["target"].astype(int),
                                       "p": p}))
        # Benchmark: rank only by how close core capital is to the minimum (no model at all).
        if "capital_headroom" in test:
            h = test["capital_headroom"].fillna(train["capital_headroom"].median())
            preds.append(pd.DataFrame({"sacco_id": test["sacco_id"], "sacco": test["sacco"], "year": y,
                                       "model": "headroom_rule", "target": test["target"].astype(int),
                                       "p": 1 / (1 + h.clip(lower=-50).add(1).clip(lower=0.01))}))
    return pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()


def explain(model, X: pd.DataFrame, feats: list[str], name: str) -> pd.DataFrame:
    """Per-SACCO contributions to the risk score (log-odds scale)."""
    if name == "gbm":
        try:
            import shap
            vals = shap.TreeExplainer(model).shap_values(X[feats])
            vals = vals[1] if isinstance(vals, list) else vals
            return pd.DataFrame(vals, columns=feats, index=X.index)
        except Exception as e:  # fall back if SHAP cannot handle this model version
            print(f"SHAP failed ({e}); using permutation-free linear fallback.")
    imp, scaler, lr = model.named_steps.values() if name == "logistic" else (None, None, None)
    if lr is None:
        return pd.DataFrame(0.0, columns=feats, index=X.index)
    Z = scaler.transform(imp.transform(X[feats]))
    contrib = Z * lr.coef_[0]
    return pd.DataFrame(contrib[:, : len(feats)], columns=feats, index=X.index)


def plots(bt: pd.DataFrame, champion: str, imp: pd.Series) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, d in bt.groupby("model"):
        if d["target"].nunique() == 2:
            fpr, tpr, _ = roc_curve(d["target"], d["p"])
            ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(d['target'], d['p']):.2f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Out-of-time ROC")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(FIGURES / "roc.png", dpi=150); plt.close(fig)

    d = bt[bt["model"] == champion]
    fig, ax = plt.subplots(figsize=(5, 5))
    frac, mean = calibration_curve(d["target"], d["p"], n_bins=8, strategy="quantile")
    ax.plot(mean, frac, "o-", label=champion)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel="Predicted probability", ylabel="Observed distress rate", title="Calibration")
    ax.legend(); fig.tight_layout(); fig.savefig(FIGURES / "calibration.png", dpi=150); plt.close(fig)

    top = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh([LABELS.get(i, i) for i in top.index], top.values, color="#0B1F3A")
    ax.set(xlabel="Mean |contribution| to risk score", title="What drives the risk score")
    fig.tight_layout(); fig.savefig(FIGURES / "drivers.png", dpi=150); plt.close(fig)


def _label_summary(df: pd.DataFrame) -> None:
    """Per year: SACCOs, share in distress now, labelled rows, share distressed next year."""
    g = df.groupby("year")
    t = pd.DataFrame({
        "saccos": g["sacco_id"].nunique(),
        "distress_now": g["distress"].mean().round(3),
        "labelled": g["target"].apply(lambda s: int(s.notna().sum())),
        "new_distress_next": g["target"].mean().round(3),
        "exits_next": g["exit_next"].sum().astype(int) if "exit_next" in df else 0,
    })
    print("\nLabels by year (new_distress_next = share of currently healthy SACCOs in distress next year):")
    print(t.to_string())
    reasons = df.loc[df["distress"], "distress_reasons"].str.split(";").explode().value_counts()
    if not reasons.empty:
        print("\nDistress reasons (SACCO-years):\n" + reasons.to_string() + "\n")


def run(demo: bool = False) -> dict:
    ensure_dirs()
    path = DEMO_PANEL if demo else PANEL
    if not path.exists():
        hint = "python -m sacco_ews.demo_data" if demo else "python -m sacco_ews.build_panel"
        sys.exit(f"Missing {path}. Run `{hint}` first.")
    cfg = load_model_config()
    panel = pd.read_csv(path)
    events = None
    ev_path = path.parent / "events.csv"
    if not demo and ev_path.exists():
        events = pd.read_csv(ev_path)
    df = add_distress(add_features(panel, cfg), cfg, events)
    start = cfg.get("model_start_year")
    if not demo and not start and "core_capital_to_assets" in df:
        cov = df.groupby("year")["core_capital_to_assets"].apply(lambda s: s.notna().mean())
        start = int(cov[cov > 0.5].index.min()) if (cov > 0.5).any() else None
    if start and not demo:
        df.loc[df["year"] < start, "target"] = np.nan
        print(f"Model years start in {start} (first year with per-SACCO capital ratios).")
    _label_summary(df)
    feats = feature_list(df[df["year"] >= (start or 0)] if not demo else df)
    lab = df[df["target"].notna()]
    print(f"Labelled SACCO-years: {len(lab)} ({int(lab['target'].sum())} distress events, "
          f"{lab['target'].mean():.1%}) across years {sorted(int(y) for y in lab['year'].unique())}")

    bt = backtest(df, feats, cfg)
    if bt.empty:
        sys.exit("Not enough labelled years or events to backtest. Add more report years.")
    val = cfg.get("validation", {})
    metrics = {"synthetic_data": bool(panel.get("is_synthetic", pd.Series([False])).any()),
               "features": feats, "models": {}}
    for name, d in bt.groupby("model"):
        m = score(d["target"], d["p"])
        m["auc_95ci"] = bootstrap_auc(d["target"], d["p"], val.get("bootstrap", 500), val.get("random_state", 42))
        m["by_year"] = {int(y): score(g["target"], g["p"]) for y, g in d.groupby("year")}
        metrics["models"][name] = m
    # Distress is rare, so choose on PR-AUC (how well the top of the list is filled with real
    # cases); prefer the simpler logistic model unless the boosted model is clearly better.
    pr = {k: v["pr_auc"] or 0 for k, v in metrics["models"].items() if k != "headroom_rule"}
    champion = "gbm" if pr.get("gbm", 0) > pr.get("logistic", 0) * 1.1 else "logistic"
    metrics["champion"] = champion

    # Final model on all labelled years; score the latest year (outcome not yet known).
    feats = usable(lab, feats)
    metrics["features"] = feats
    model = make_models(val.get("random_state", 42))[champion]
    model.fit(lab[feats], lab["target"].astype(int))
    latest_year = int(df["year"].max())
    latest = df[df["year"] == latest_year].copy()
    latest["risk"] = model.predict_proba(latest[feats])[:, 1]
    # No current core capital figure: the SACCO cannot be assessed, so it gets no score.
    no_data = latest["core_capital_to_assets"].isna() if "core_capital_to_assets" in latest else False
    latest.loc[no_data, "risk"] = np.nan
    contrib = explain(model, latest, feats, champion)
    imp = contrib.abs().mean().sort_values(ascending=False)

    def drivers(i):
        row = contrib.loc[i].sort_values(ascending=False)
        up = [f"{LABELS.get(k, k)}" for k, v in row.items() if v > 0][:3]
        return "; ".join(up)

    latest["top_risk_drivers"] = [drivers(i) for i in latest.index]
    # Bands rank only SACCOs that are currently fine: those are the early warnings.
    # SACCOs already in distress this year are reported separately.
    ok = ~latest["distress"].astype(bool) & latest["risk"].notna()
    latest["risk_band"] = "Already in distress"
    latest.loc[~latest["distress"].astype(bool) & latest["risk"].isna(), "risk_band"] = "Not enough data"
    latest.loc[ok, "risk_band"] = pd.cut(latest.loc[ok, "risk"].rank(pct=True), [0, 0.7, 0.9, 1.0],
                                         labels=["Low", "Watch", "High"], include_lowest=True).astype(str)
    cols = ["sacco_id", "sacco", "sacco_type", "year", "risk", "risk_band", "top_risk_drivers",
            "distress", "distress_reasons"] + feats
    latest[cols].sort_values("risk", ascending=False).to_csv(OUTPUTS / "scores_latest.csv", index=False)
    contrib.assign(sacco_id=latest["sacco_id"]).to_csv(OUTPUTS / "contributions_latest.csv", index=False)
    bt.to_csv(OUTPUTS / "backtest_predictions.csv", index=False)
    imp.rename("mean_abs_contribution").to_csv(OUTPUTS / "feature_importance.csv")
    df.to_csv(OUTPUTS / "panel_features.csv", index=False)
    metrics["latest_year"] = latest_year
    metrics["n_scored"] = int(len(latest))
    json.dump(metrics, open(OUTPUTS / "metrics.json", "w"), indent=2, default=str)
    plots(bt, champion, imp)

    print("\nOut-of-time backtest (pooled across test years):")
    for name, m in metrics["models"].items():
        lo, hi = m["auc_95ci"]
        print(f"  {name:9s} AUC {m['auc']:.3f} (95% CI {lo:.2f}-{hi:.2f})  PR-AUC {m['pr_auc']:.3f}  "
              f"top-10% capture {m['top_decile_capture']:.0%}  base rate {m['base_rate']:.1%}")
    print(f"Champion: {champion}. Scored {len(latest)} SACCOs for {latest_year} -> outputs/scores_latest.csv")
    if metrics["synthetic_data"]:
        print("NOTE: these results are from SYNTHETIC demo data. Do not publish them.")
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="use the synthetic demo panel")
    run(ap.parse_args(argv).demo)


if __name__ == "__main__":
    main()
