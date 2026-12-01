"""Sanity checks on the real-data run, before anything is published.

    python -m sacco_ews.check > check_log.txt

Prints:
  1. Distress by year, split DT / NWDT
  2. Spot-check values for named SACCOs, with the report pages to compare against
  3. The model's watchlist for next year (top 15 currently compliant SACCOs)
  4. Fuzzy name matches to review
  5. Exits before 2021 (likely name mismatches, not real exits)
  6. Model metrics
  7. Every distress case in the test years: what happened, and how each method ranked it
"""

import json

import pandas as pd
import yaml

from .clean import normalise_name
from .features import add_distress, add_features, load_model_config
from .paths import CONFIG, OUTPUTS, PANEL, PROCESSED

SPOT_CHECK = ["SHOPPERS", "MWALIMU NATIONAL", "STIMA", "UNITED WOMEN", "TAA", "TETRA PAK", "JOINAS"]
SHOW = ["total_assets", "core_capital_to_assets", "core_capital_to_deposits",
        "institutional_capital_to_assets", "retained_earnings_to_core_capital", "npl_ratio"]


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    cfg = load_model_config()
    panel = pd.read_csv(PANEL)
    events = pd.read_csv(PROCESSED / "events.csv") if (PROCESSED / "events.csv").exists() else None
    df = add_distress(add_features(panel, cfg), cfg, events)

    section("1. Share of SACCOs below the core capital minimum (or negative), by year and type")
    t = df[df["year"] >= 2021].groupby(["year", "sacco_type"])["distress"].agg(["sum", "count", "mean"])
    t.columns = ["in_distress", "saccos", "share"]
    t["share"] = t["share"].round(3)
    print(t.unstack("sacco_type").to_string())

    section("2. Spot-check: compare these with the report appendices")
    pages = {}
    for f in sorted((CONFIG / "auto").glob("*.yaml")):
        a = yaml.safe_load(open(f, encoding="utf-8"))
        for s in a["sections"]:
            if s["kind"] == "stability":
                pages[(a["year"], s["sacco_type"])] = f"{s['pages'][0]}-{s['pages'][-1]}"
    df["_key"] = df["sacco"].fillna("").map(normalise_name)
    for name in SPOT_CHECK:
        rows = df[df["_key"].str.startswith(normalise_name(name))]
        rows = rows[rows["year"] >= 2023]
        if rows.empty:
            print(f"\n{name}: not found")
            continue
        print(f"\n{name}")
        for _, r in rows.iterrows():
            src = pages.get((int(r["year"]), r["sacco_type"])) or pages.get((int(r["year"]) + 1, r["sacco_type"]))
            vals = "  ".join(f"{c}={r[c]:.2f}" for c in SHOW if c in r and pd.notna(r[c]))
            print(f"  {int(r['year'])} {r['sacco_type']:4s} {vals}  distress={bool(r['distress'])}"
                  f"  [stability appendix pages {src} of the {int(r['year'])} report]")

    section("3. Watchlist: currently compliant SACCOs with the highest risk for next year")
    sc_path = OUTPUTS / "scores_latest.csv"
    if sc_path.exists():
        sc = pd.read_csv(sc_path)
        cols = [c for c in ["sacco", "sacco_type", "risk", "risk_band", "core_capital_to_assets",
                            "npl_ratio", "asset_growth", "top_risk_drivers"] if c in sc]
        top = sc[sc["risk_band"] != "Already in distress"].sort_values("risk", ascending=False).head(15)
        print(top[cols].round(3).to_string(index=False))
        print(f"\nAlready in distress in {int(sc['year'].max())}: "
              f"{(sc['risk_band'] == 'Already in distress').sum()} SACCOs")
        print(", ".join(sc.loc[sc["risk_band"] == "Already in distress", "sacco"].head(30).tolist()))

    section("4. Fuzzy name matches (check each pair is really the same SACCO)")
    nm = pd.read_csv(PROCESSED / "name_map.csv")
    fz = nm[nm["method"] == "fuzzy"]
    for _, r in fz.iterrows():
        print(f"  {int(r['year'])}: '{r['raw_name']}' -> '{r['canonical']}' (score {r['score']:.0f})")
    rn = pd.read_csv(PROCESSED / "renames.csv")
    det = rn[rn.get("source", "") == "matching figures"] if "source" in rn else rn
    print(f"\nName changes detected from matching figures: {len(det)} (first 15)")
    for _, r in det.head(15).iterrows():
        print(f"  {r['year']}: {r['old_name']} -> {r['new_name']}")

    section("5. Exits by year (before 2021 these are probably spelling differences, not real exits)")
    ex = df[df["exit_next"]].groupby("year")["sacco"].apply(lambda s: ", ".join(s.astype(str).head(8)))
    for y, names in ex.items():
        print(f"  {int(y)} -> {int(y) + 1}: {(df[(df['year'] == y)]['exit_next']).sum():3d}  e.g. {names}")

    section("6. Model metrics")
    mp = OUTPUTS / "metrics.json"
    if mp.exists():
        m = json.load(open(mp))
        print(f"Champion: {m['champion']}   latest year scored: {m['latest_year']}   synthetic: {m['synthetic_data']}")
        for name, v in m["models"].items():
            lo, hi = v["auc_95ci"]
            print(f"  {name:9s} AUC {v['auc']:.3f} ({lo:.2f}-{hi:.2f})  PR-AUC {v['pr_auc']:.3f}  "
                  f"top-10% {v['top_decile_capture']:.0%}  events {v['events']}  n {v['n']}")
            for y, b in v["by_year"].items():
                auc = f"{b['auc']:.3f}" if b["auc"] is not None else "n/a"
                print(f"      test year {y}: AUC {auc}  events {b['events']}  SACCOs {b['n']}")
        print("Features used:", ", ".join(m["features"]))

    section("7. The distress cases the backtest was scored on (what happened next year, and the ranking)")
    bp = OUTPUTS / "backtest_predictions.csv"
    if bp.exists():
        bt = pd.read_csv(bp)
        bt["pct_rank"] = bt.groupby(["model", "year"])["p"].rank(pct=True, ascending=False)
        ranks = bt.pivot_table(index=["sacco_id", "year"], columns="model", values="pct_rank").add_prefix("top_")
        ev = bt[(bt["target"] == 1)][["sacco_id", "sacco", "year"]].drop_duplicates()
        nxt = df[["sacco_id", "year", "distress", "distress_reasons", "asset_growth", "core_capital_to_assets"]].copy()
        nxt["year"] -= 1
        nxt.columns = ["sacco_id", "year", "distress_next", "reasons_next", "asset_growth_next", "cca_next"]
        cur = df[["sacco_id", "year", "sacco_type", "core_capital_to_assets", "capital_headroom", "exit_next"]]
        ev = ev.merge(cur, on=["sacco_id", "year"], how="left").merge(nxt, on=["sacco_id", "year"], how="left")
        ev = ev.merge(ranks, left_on=["sacco_id", "year"], right_index=True, how="left")

        def what(r):
            if r["exit_next"]:
                return "left the report (exit)"
            if r["distress_next"]:
                return str(r["reasons_next"])
            if pd.notna(r["asset_growth_next"]) and r["asset_growth_next"] < -15:
                return f"assets fell {r['asset_growth_next']:.0f}%"
            return "other"
        ev["what_happened"] = ev.apply(what, axis=1)
        cols = ["year", "sacco", "sacco_type", "core_capital_to_assets", "cca_next", "what_happened"] + \
            [c for c in ev.columns if c.startswith("top_")]
        print("top_<method> = position in that year's ranking (0.05 = in the riskiest 5%)\n")
        print(ev[cols].sort_values(["year", "sacco"]).round(2).to_string(index=False))
        print("\nCases by type:\n" + ev["what_happened"].str.split(";").str[0].value_counts().to_string())


if __name__ == "__main__":
    main()
