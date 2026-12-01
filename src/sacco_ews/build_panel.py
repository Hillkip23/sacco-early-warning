"""Step 2: turn the SASRA tables into one SACCO-year panel.

    python -m sacco_ews.build_panel

Sources, per year:
  - config/auto/<year>.yaml, written by `python -m sacco_ews.scan` (normal route), or
  - a manual entry under `years:` in config/tables.yaml (overrides auto for that year).

Each report prints the current and the previous year. Current-year figures come from
that year's own report; previous-year figures are used only to fill gaps (this is how
the 2017 report also gives 2016).

Writes:
  data/processed/panel.csv     one row per SACCO per year
  data/processed/events.csv    exits with reasons (revoked vs voluntary)
  data/processed/name_map.csv  how each printed name was matched; review "fuzzy" rows
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import yaml

from .clean import build_name_map, normalise_name, title_case, to_number
from .paths import CONFIG, INTERIM, PANEL, PROCESSED, ensure_dirs
from .rows import parse_table

MONEY = ["total_assets", "deposits", "gross_loans", "core_capital", "institutional_capital",
         "total_income", "external_borrowings"]
RATIOS = ["core_capital_to_assets", "core_capital_to_deposits", "institutional_capital_to_assets",
          "retained_earnings_to_core_capital", "core_capital_to_trwa", "liquidity_ratio",
          "npl_ratio", "external_borrowing_to_assets"]
OTHER = ["members", "county"]
FIELDS = MONEY + RATIOS + OTHER
UNITS = {"ksh": 1e-6, "thousands": 1e-3, "millions": 1.0, "billions": 1e3}


def _read(year: int, tid: str) -> pd.DataFrame:
    path = INTERIM / str(year) / "tables" / f"{tid}.csv"
    if not path.exists():
        sys.exit(f"{year}: table {tid} not found at {path}. Re-run extract.")
    return pd.read_csv(path, header=None, dtype=str).fillna("")


def _load_sequence(year: int, s: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Auto section -> (current-year rows, previous-year rows), money in KSh millions."""
    frames = [parse_table(_read(year, t), s["n_values"])[0] for t in s["table_ids"]]
    df = pd.concat(frames, ignore_index=True).drop_duplicates("rank")
    cur = pd.DataFrame({"raw_name": df["raw_name"]})
    prev = pd.DataFrame({"raw_name": df["raw_name"]})
    for i, v in enumerate(s["values"]):
        if not v:
            continue
        field, is_prev = (v.split("@")[0], True) if "@" in v else (v, False)
        vals = df[f"v{i}"] * (s.get("unit_factor", 1.0) if field in MONEY else 1.0)
        (prev if is_prev else cur)[field] = vals.values
    for d in (cur, prev):
        d["sacco_type"] = s["sacco_type"]
        d["key"] = d["raw_name"].map(normalise_name)
        if s["kind"] == "growth":
            # Figures are printed to 2 decimals: KSh 10 million steps when in billions.
            d["money_step"] = 0.01 * s.get("unit_factor", 1.0)
    if not any("@prev" in str(v) for v in s["values"]):
        prev = prev.iloc[0:0]  # one-year table: no previous-year rows
    return cur, prev


def _load_columns(year: int, spec: dict) -> pd.DataFrame:
    """Manual spec with fixed column numbers (config/tables.yaml)."""
    frames = [_read(year, t).iloc[int(spec.get("header_rows", 1)):] for t in spec["table_ids"]]
    df = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({"raw_name": df[int(spec["name_col"])].str.strip()})
    out = out[out["raw_name"].map(normalise_name).str.len() > 1]
    out = out[~out["raw_name"].str.match(r"(?i)^(sub-?)?total|industry|average")]
    factor = UNITS[spec.get("units", "millions")]
    for col, field in (spec.get("columns") or {}).items():
        if field not in FIELDS:
            sys.exit(f"{year}/{spec.get('name')}: unknown field '{field}'. Use one of {FIELDS}.")
        values = df.loc[out.index, int(col)]
        out[field] = values.str.strip() if field == "county" else \
            values.map(to_number) * (factor if field in MONEY else 1.0)
    if "sacco_type" in spec:
        out["sacco_type"] = spec["sacco_type"]
    out["key"] = out["raw_name"].map(normalise_name)
    return out


def _merge(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine several tables for one year on the SACCO key (first non-missing wins)."""
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=["key", "raw_name"])
    out = parts[0].drop_duplicates("key").set_index("key")
    for p in parts[1:]:
        out = out.combine_first(p.drop_duplicates("key").set_index("key"))
    return out.reset_index()


def collect(cfg: dict) -> dict:
    """Read every configured year: own rows, prev rows, licensed keys, events."""
    manual = {int(y): v for y, v in (cfg.get("years") or {}).items()}
    auto = {}
    auto_dir = CONFIG / "auto"
    if cfg.get("use_auto", True) and auto_dir.exists():
        for f in sorted(auto_dir.glob("*.yaml")):
            a = yaml.safe_load(open(f))
            auto[int(a["year"])] = a
    years = sorted(set(manual) | set(auto))
    if not years:
        sys.exit("No years configured. Run `python -m sacco_ews.scan --all` or fill config/tables.yaml.")

    data = {}
    for y in years:
        own, prev, licensed, events, listed_renames = [], [], None, [], []
        if y in manual:
            m = manual[y]
            own = [_load_columns(y, t) for t in m.get("tables") or []]
            if m.get("licensed"):
                licensed = set().union(*[set(_load_columns(y, t)["key"]) for t in m["licensed"]])
            for spec in m.get("events") or []:
                ev = _load_columns(y, spec)
                events += [{"name": n, "event": spec["event"], "reason": ""} for n in ev["raw_name"]]
        else:
            a = auto[y]
            for s in a["sections"]:
                c, p = _load_sequence(y, s)
                own.append(c); prev.append(p)
            growth = [s for s in a["sections"] if s["kind"] == "growth"]
            if growth and cfg.get("presence_is_licensed", True):
                licensed = set().union(*[set(_load_sequence(y, s)[0]["key"]) for s in growth])
            events = a.get("events") or []
            listed_renames = a.get("renames") or []
        data[y] = {"own": _merge(own), "prev": _merge(prev), "licensed": licensed, "events": events,
                   "renames": listed_renames}
    return data


def detect_renames(data: dict, tol: float = 6.0) -> pd.DataFrame:
    """Find SACCOs that changed name between reports, using the numbers.

    A name in report y+1 that was not in report y, whose previous-year total assets and
    deposits match (within rounding) a name in report y that is missing from report y+1,
    is the same SACCO under a new name.
    """
    out = []
    for y in sorted(data):
        if y + 1 not in data:
            continue
        own, nxt_prev = data[y]["own"], data[y + 1]["prev"]
        if own.empty or nxt_prev.empty or "total_assets" not in own or "total_assets" not in nxt_prev:
            continue
        gone = own[~own["key"].isin(nxt_prev["key"])]
        new = nxt_prev[~nxt_prev["key"].isin(own["key"])]
        for _, n in new.iterrows():
            # Allow 1.5 printed steps of rounding (KSh 15m when figures are in billions to 2 decimals).
            t = max(tol, 1.5 * float(n.get("money_step", 0) or 0))
            cand = gone[(gone["sacco_type"] == n["sacco_type"]) &
                        ((gone["total_assets"] - n["total_assets"]).abs() <= t)]
            if "deposits" in gone and pd.notna(n.get("deposits")):
                cand = cand[(cand["deposits"] - n["deposits"]).abs() <= t]
            if len(cand) == 1:
                o = cand.iloc[0]
                out.append({"year": y + 1, "old_name": o["raw_name"], "new_name": n["raw_name"],
                            "total_assets_prev": n["total_assets"]})
    return pd.DataFrame(out, columns=["year", "old_name", "new_name", "total_assets_prev"])


def build(config_path=CONFIG / "tables.yaml") -> pd.DataFrame:
    ensure_dirs()
    cfg = yaml.safe_load(open(config_path)) if config_path.exists() else {}
    data = collect(cfg or {})

    names: dict[int, list[str]] = {}
    for y, d in data.items():
        names.setdefault(y, []).extend(d["own"]["raw_name"].tolist())
        names.setdefault(y - 1, []).extend(d["prev"]["raw_name"].tolist())
        names[y].extend(e["name"] for e in d["events"])
    names = {y: list(dict.fromkeys(v)) for y, v in names.items() if v}

    overrides = {}
    if (CONFIG / "name_overrides.csv").exists():
        o = pd.read_csv(CONFIG / "name_overrides.csv").dropna()
        overrides = dict(zip(o["raw_name"], o["canonical_name"]))
    renames = detect_renames(data)
    listed = pd.DataFrame([dict(r, year=y, source="listed in report") for y, d in data.items()
                           for r in d.get("renames", [])])
    renames["source"] = "matching figures"
    renames = pd.concat([renames, listed], ignore_index=True) if not listed.empty else renames
    renames.to_csv(PROCESSED / "renames.csv", index=False)
    for r in renames.itertuples():
        overrides.setdefault(r.new_name, r.old_name)
    nmap = build_name_map(names, overrides)
    nmap.to_csv(PROCESSED / "name_map.csv", index=False)
    key_id = {(r.year, r.key): r.sacco_id for r in nmap.itertuples()}
    # Show each SACCO under its most recent printed name (e.g. Shoppers, not its old name Naku).
    latest = nmap.sort_values("year").groupby("sacco_id").tail(1).set_index("sacco_id")["key"]
    id_name = latest.map(title_case).to_dict()

    def with_ids(df, year):
        df = df.copy()
        df["year"] = year
        df["sacco_id"] = [key_id.get((year, k)) for k in df["key"]]
        return df.dropna(subset=["sacco_id"])

    own = pd.concat([with_ids(d["own"], y) for y, d in data.items()], ignore_index=True)
    prev = pd.concat([with_ids(d["prev"], y - 1) for y, d in data.items() if not d["prev"].empty],
                     ignore_index=True) if any(not d["prev"].empty for d in data.values()) else pd.DataFrame()
    panel = own.drop_duplicates(["sacco_id", "year"]).set_index(["sacco_id", "year"])
    if not prev.empty:
        panel = panel.combine_first(prev.drop_duplicates(["sacco_id", "year"]).set_index(["sacco_id", "year"]))
    panel = panel.reset_index()

    # Licensed: 1 if in that year's report, 0 if the report exists but the SACCO is absent.
    lic_rows = []
    for y, d in data.items():
        if d["licensed"] is not None:
            lic_rows += [{"year": y, "sacco_id": key_id[(y, k)], "licensed": 1}
                         for k in d["licensed"] if (y, k) in key_id]
    years_with_list = {y for y, d in data.items() if d["licensed"] is not None}
    if lic_rows:
        lic = pd.DataFrame(lic_rows).drop_duplicates()
        panel = panel.drop(columns=[c for c in ["licensed"] if c in panel]).merge(
            lic, on=["sacco_id", "year"], how="left")
        panel["licensed"] = np.where(panel["year"].isin(years_with_list), panel["licensed"].fillna(0), np.nan)
    else:
        panel["licensed"] = np.nan

    ev_rows = []
    for y, d in data.items():
        for e in d["events"]:
            k = normalise_name(e["name"])
            ev_rows.append({"year": y, "sacco_id": key_id.get((y, k)), "name": e["name"],
                            "event": e["event"], "reason": e.get("reason", "")})
    events = pd.DataFrame(ev_rows, columns=["year", "sacco_id", "name", "event", "reason"])
    events.to_csv(PROCESSED / "events.csv", index=False)
    revoked = events[events["event"] != "voluntary_exit"].dropna(subset=["sacco_id"])
    revoked = revoked.groupby(["year", "sacco_id"])["event"].first().reset_index()
    panel = panel.merge(revoked, on=["year", "sacco_id"], how="left") if not revoked.empty \
        else panel.assign(event=np.nan)

    panel["sacco"] = panel["sacco_id"].map(id_name)
    panel["is_synthetic"] = False
    keep = ["sacco_id", "sacco", "year", "sacco_type"] + [f for f in FIELDS if f in panel] + \
        ["money_step", "licensed", "event", "is_synthetic"]
    panel = panel.reindex(columns=keep).sort_values(["sacco_id", "year"])
    panel.to_csv(PANEL, index=False)
    _summary(panel, nmap, events)
    if not renames.empty:
        print(f"Name changes used: {len(renames)} (see data/processed/renames.csv)")
    return panel


def _summary(panel, nmap, events):
    print(f"Panel: {panel['sacco_id'].nunique()} SACCOs, years {int(panel['year'].min())}-"
          f"{int(panel['year'].max())}, {len(panel)} rows -> {PANEL}")
    counts = panel.groupby(["year", "sacco_type"]).size().unstack(fill_value=0)
    print("\nSACCOs per year and type:\n" + counts.to_string())
    fields = [f for f in FIELDS if f in panel and panel[f].notna().any()]
    cov = panel.groupby("year")[fields].apply(lambda d: d.notna().mean().round(2))
    print("\nShare of SACCOs with each field:\n" + cov.T.to_string())
    print(f"\nName matching: {(nmap['method'] == 'fuzzy').sum()} fuzzy matches to review in "
          "data/processed/name_map.csv")
    if not events.empty:
        unmatched = events["sacco_id"].isna().sum()
        print(f"Exit events: {len(events)} ({(events['event'] == 'voluntary_exit').sum()} voluntary), "
              f"{unmatched} not matched to a SACCO in the tables")


if __name__ == "__main__":
    build()
