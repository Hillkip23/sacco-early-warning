"""Step 3: features for each SACCO-year, distress flags, and the next-year target."""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from .paths import CONFIG

BASE_FEATURES = [
    "log_assets", "asset_growth", "deposit_growth", "loan_growth", "income_growth",
    "loans_to_deposits", "loans_to_assets", "deposits_to_assets", "income_to_assets",
    "core_capital_to_assets", "core_capital_to_deposits", "institutional_capital_to_assets",
    "retained_earnings_to_core_capital", "liquidity_ratio", "npl_ratio", "external_borrowing_to_assets",
    "d_core_capital_to_assets", "d_npl_ratio", "capital_headroom",
    "size_rank_pct", "d_size_rank_pct", "is_nwdt", "breach_count_now",
]
# years_in_data is computed for reference but not used: it mostly proxies calendar time.

RATIO_COLS = ["core_capital_to_assets", "core_capital_to_deposits", "institutional_capital_to_assets",
              "retained_earnings_to_core_capital", "liquidity_ratio", "npl_ratio",
              "external_borrowing_to_assets"]


def load_model_config(path=CONFIG / "model.yaml") -> dict:
    return yaml.safe_load(open(path))


def _safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    return out.replace([np.inf, -np.inf], np.nan)


def thresholds_for(cfg: dict, sacco_type: str) -> dict:
    by_type = cfg.get("thresholds_by_type") or {}
    return by_type.get(str(sacco_type).upper(), cfg.get("thresholds") or {})


def add_features(panel: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    df = panel.sort_values(["sacco_id", "year"]).copy()
    for c in ["total_assets", "deposits", "gross_loans", "core_capital", "institutional_capital",
              "total_income", "external_borrowings", "licensed", "event"] + RATIO_COLS:
        if c not in df:
            df[c] = np.nan

    df["core_capital_to_assets"] = df["core_capital_to_assets"].fillna(
        100 * _safe_div(df["core_capital"], df["total_assets"]))
    df["institutional_capital_to_assets"] = df["institutional_capital_to_assets"].fillna(
        100 * _safe_div(df["institutional_capital"], df["total_assets"]))
    df["external_borrowing_to_assets"] = df["external_borrowing_to_assets"].fillna(
        100 * _safe_div(df["external_borrowings"], df["total_assets"]))

    g = df.groupby("sacco_id", group_keys=False)
    consecutive = (df["year"] - g["year"].shift(1)) == 1

    # Rounding guard: a SACCO printed as KSh 0.09bn can be anywhere from 0.085 to 0.095bn,
    # so year-on-year changes below ~1 rounding step are noise. Drop growth rates and money
    # ratios where one printed step is more than 2% (growth) or 5% (ratios) of the base.
    step = df["money_step"] if "money_step" in df else pd.Series(0.0, index=df.index)
    step = step.fillna(0.0)
    max_step = np.maximum(step, g["money_step"].shift(1).fillna(0.0)) if "money_step" in df else step

    def growth(col):
        prev = g[col].shift(1)
        noisy = (max_step / prev.abs()) > 0.02
        return np.where(consecutive & ~noisy, 100 * _safe_div(df[col] - prev, prev.abs()), np.nan)

    def ratio(num, den):
        noisy = (step / df[den].abs()) > 0.05
        return (100 * _safe_div(df[num], df[den])).where(~noisy)

    df["log_assets"] = np.log1p(df["total_assets"].clip(lower=0))
    df["asset_growth"] = growth("total_assets")
    df["deposit_growth"] = growth("deposits")
    df["loan_growth"] = growth("gross_loans")
    df["income_growth"] = growth("total_income")
    df["loans_to_deposits"] = ratio("gross_loans", "deposits")
    df["loans_to_assets"] = ratio("gross_loans", "total_assets")
    df["deposits_to_assets"] = ratio("deposits", "total_assets")
    df["income_to_assets"] = ratio("total_income", "total_assets")
    for c in ["core_capital_to_assets", "npl_ratio"]:
        df[f"d_{c}"] = np.where(consecutive, df[c] - g[c].shift(1), np.nan)

    # Distance above the core-capital minimum for this SACCO's type (DT 10%, NWDT 8%).
    cfg = cfg or load_model_config()
    mins = df["sacco_type"].map(lambda t: (thresholds_for(cfg, t).get("core_capital_to_assets") or {}).get("min", 10))
    df["capital_headroom"] = df["core_capital_to_assets"] - mins

    df["size_rank_pct"] = df.groupby(["year", "sacco_type"])["total_assets"].rank(pct=True)
    df["d_size_rank_pct"] = np.where(consecutive, df["size_rank_pct"] - g["size_rank_pct"].shift(1), np.nan)
    df["is_nwdt"] = (df["sacco_type"].astype(str).str.upper() == "NWDT").astype(float)
    df["years_in_data"] = g.cumcount() + 1
    return df


def add_distress(df: pd.DataFrame, cfg: dict, events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Flag distress in each year, then the target: new distress in the following year."""
    out = df.copy()
    breach_cols = []
    for col in RATIO_COLS:
        flag = pd.Series(False, index=out.index)
        any_rule = False
        for stype in out["sacco_type"].dropna().unique():
            rule = thresholds_for(cfg, stype).get(col)
            if not rule:
                continue
            any_rule = True
            m = out["sacco_type"] == stype
            if "min" in rule:
                flag |= m & (out[col] < rule["min"])
            if "max" in rule:
                flag |= m & (out[col] > rule["max"])
        if any_rule:
            out[f"breach_{col}"] = flag & out[col].notna()
            breach_cols.append(f"breach_{col}")
    out["breach_count_now"] = out[breach_cols].sum(axis=1) if breach_cols else 0

    sig = cfg.get("signals") or {}
    distress = pd.Series(False, index=out.index)
    reasons = pd.Series("", index=out.index)

    def mark(flag, label):
        nonlocal distress, reasons
        flag = flag.fillna(False).astype(bool)
        distress |= flag
        reasons = reasons.where(~flag, reasons + label + ";")

    if sig.get("breach", True):
        target_ratios = cfg.get("distress_ratios") or [c.replace("breach_", "") for c in breach_cols]
        for b in breach_cols:
            if b.replace("breach_", "") in target_ratios:
                mark(out[b], b.replace("breach_", "").replace("_", " ") + " below minimum")
    if sig.get("negative_core_capital", True):
        mark(out["core_capital_to_assets"] < 0, "negative core capital")
    if sig.get("event", True):
        mark(out["event"].notna() & (out["event"].astype(str) != "nan"), "licence revoked")
    out["distress"] = distress
    out["distress_reasons"] = reasons.str.rstrip(";")

    g = out.groupby("sacco_id", group_keys=False)
    has_next = (g["year"].shift(-1) - out["year"]) == 1
    target = g["distress"].shift(-1).where(has_next).astype(float)

    # Exit: licensed in t, missing from the t+1 report, and not a voluntary merger.
    out["exit_next"] = False
    if sig.get("exit", True) and out["licensed"].notna().any():
        years_with_list = set(out.loc[out["licensed"].notna(), "year"])
        nxt_lic = g["licensed"].shift(-1)
        exited = (out["licensed"] == 1) & out["year"].add(1).isin(years_with_list) & \
            ((~has_next) | (nxt_lic == 0))
        ev = events if events is not None else pd.DataFrame(columns=["sacco_id", "year", "event"])
        ev = ev.dropna(subset=["sacco_id"])
        vol_ids = set(zip(ev.loc[ev["event"] == "voluntary_exit", "sacco_id"], ev.loc[ev["event"] == "voluntary_exit", "year"]))
        rev_ids = set(zip(ev.loc[ev["event"] == "revoked", "sacco_id"], ev.loc[ev["event"] == "revoked", "year"]))
        voluntary = pd.Series([(s, y) in vol_ids or (s, y + 1) in vol_ids
                               for s, y in zip(out["sacco_id"], out["year"])], index=out.index)
        revoked = pd.Series([(s, y) in rev_ids or (s, y + 1) in rev_ids
                             for s, y in zip(out["sacco_id"], out["year"])], index=out.index)
        exited &= ~voluntary
        out["exit_next"] = exited
        if sig.get("exit") == "revoked_only":
            exited &= revoked  # unexplained exits are mostly mergers or renames, not failures
        target = pd.Series(np.where(exited, 1.0, target), index=out.index)
    if sig.get("asset_drop_pct") is not None:
        drop = g["asset_growth"].shift(-1).where(has_next) < -float(sig["asset_drop_pct"])
        target = pd.Series(np.where(drop, 1.0, target), index=out.index)

    out["target"] = target
    out.loc[out["year"] == out["year"].max(), "target"] = np.nan  # future unknown
    if cfg.get("new_distress_only", True):
        out.loc[out["distress"], "target"] = np.nan
    return out


def feature_list(df: pd.DataFrame) -> list[str]:
    return [f for f in BASE_FEATURES if f in df and df[f].notna().any()]
