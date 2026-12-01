"""Step 1b: find the per-SACCO appendix tables and write config/auto/<year>.yaml.

    python -m sacco_ews.scan --year 2025
    python -m sacco_ews.scan --all
    python -m sacco_ews.scan --all --diagnose     # print every candidate page

What the SASRA reports contain (checked on the 2017-2025 reports):

  Growth appendix (DT from 2017, NWDT from 2021), always in this column order:
      total assets, total deposits, loans, total income
      one year per measure up to the 2021 report, two years (previous, current) from 2022.
  Financial stability appendix (from the 2022 report, which also prints 2021):
      DT:   core capital/assets, core capital/deposits, institutional capital/assets,
            external borrowing/assets, [liquidity: 2022 only], NPL ratio
      NWDT: core capital/assets, core capital/deposits, retained earnings & reserves
            (or institutional capital) / core capital, external borrowing/assets,
            [liquidity: 2022 only], NPL ratio
      two years per measure.

Headers are often broken across lines ("TOTAL TOTAL GROSS TOTAL ASSETS DEPOSITS..."), so
the measures are assigned from this fixed order and the header is only used as a check.

Run `python -m sacco_ews.extract dump --year <y>` first.
"""

from __future__ import annotations

import argparse
import re
import sys

import pandas as pd
import pdfplumber
import yaml

from .paths import CONFIG, INTERIM, report_pdf
from .rows import modal_value_count, parse_row, parse_table

AUTO = CONFIG / "auto"

GROWTH_ORDER = ["total_assets", "deposits", "gross_loans", "total_income"]
STABILITY_ORDER = {
    "DT": ["core_capital_to_assets", "core_capital_to_deposits", "institutional_capital_to_assets",
           "external_borrowing_to_assets", "liquidity_ratio", "npl_ratio"],
    "NWDT": ["core_capital_to_assets", "core_capital_to_deposits", "retained_earnings_to_core_capital",
             "external_borrowing_to_assets", "liquidity_ratio", "npl_ratio"],
}

# Used to check headers and in tests; measures are assigned from the fixed orders above.
RATIO_PATTERNS = [
    (r"CORE\s*CAPITAL\s*TO\s*TOTAL\s*ASSET", "core_capital_to_assets"),
    (r"CORE\s*CAPITAL\s*TO\s*TOTAL\s*DEPOSIT", "core_capital_to_deposits"),
    (r"INSTITUTIONAL\s*CAPITAL\s*TO\s*TOTAL\s*ASSET", "institutional_capital_to_assets"),
    (r"RETAINED\s*EARNINGS|INSTITUTIONAL\s*CAPITAL\s*TO\s*CORE", "retained_earnings_to_core_capital"),
    (r"EXTERNAL\s*BORROWINGS?(\s*(TO|/)\s*TOTAL\s*ASSETS?)?", "external_borrowing_to_assets"),
    (r"\bNPL\b|NON[\s-]*PERFORMING", "npl_ratio"),
    (r"LIQUID", "liquidity_ratio"),
]
MONEY_PATTERNS = [
    (r"TOTAL\s*ASSETS?", "total_assets"),
    (r"TOTAL\s*DEPOSITS?|DEPOSIT\s*LIABILIT", "deposits"),
    (r"GROSS\s*LOANS?|NET\s*LOANS?|LOANS\s*AND\s*ADVANCES", "gross_loans"),
    (r"TOTAL\s*INCOME|TOTAL\s*REVENUE|TURNOVER", "total_income"),
]
VOLUNTARY = r"(?i)voluntar|merg|amalgamat|join(ed)? another|transfer"


def find_metrics(text: str) -> list[str]:
    """Measures named in a header, in left-to-right order (a check, not the source of truth)."""
    t = re.sub(r"\s+", " ", text.upper())
    found = []
    for pat, field in RATIO_PATTERNS + MONEY_PATTERNS:
        m = re.search(pat, t)
        if m and field not in [f for _, f in found]:
            found.append((m.start(), field))
            t = t[: m.start()] + " " * (m.end() - m.start()) + t[m.end():]
    ratios = {f for _, f in RATIO_PATTERNS}
    if any(f in ratios for _, f in found):
        found = [(pos, f) for pos, f in found if f in ratios]
    return [f for _, f in sorted(found)]


def _units(text: str) -> float:
    """Factor converting printed money to KSh millions."""
    t = re.sub(r"\s+", " ", text.upper())
    if "BILLION" in t or re.search(r"KSHS?\.?\s*B\b", t):
        return 1000.0
    if "THOUSAND" in t or "'000" in t:
        return 0.001
    return 1.0  # millions, including "(Kshs. M)" and the 2017 reversed header


def _year_order(text: str) -> str:
    years = [int(y) for y in re.findall(r"\b(20\d\d)\b", text)]
    for a, b in zip(years, years[1:]):
        if a != b:
            return "asc" if a < b else "desc"
    return "asc"


def _header_text(df: pd.DataFrame) -> str:
    lines = []
    for _, r in df.iterrows():
        if parse_row(r.tolist()):
            break
        lines.append(" ".join(str(c) for c in r.tolist() if str(c) != "nan"))
    return " ".join(lines)


def _best_table(year: int, page_rows: pd.DataFrame):
    best = None
    for r in page_rows.itertuples():
        df = pd.read_csv(INTERIM / str(year) / "tables" / f"{r.table_id}.csv", header=None, dtype=str).fillna("")
        k = modal_value_count(df)
        if not k or k < 2:
            continue
        good, _ = parse_table(df, k)
        score = (len(good), r.strategy == "lines")
        if best is None or score > best[0]:
            best = (score, r.table_id, df, k)
    return best


def _heading(text: str) -> str:
    for line in (text or "").upper().splitlines()[:12]:
        m = re.search(r"APPENDIX\s+[IVXL\d]+\s*[:.\-]?.*", line)
        if m:
            return re.sub(r"\s+", " ", m.group(0)).strip()[:120]
    return ""


def _type_from(heading: str, header: str, page_text: str) -> str:
    h = heading.upper()
    if "NWDT" in h:
        return "NWDT"
    if re.search(r"\bDT", h):
        return "DT"
    src = (header + " " + page_text[:800]).upper()
    if "RETAINED EARNINGS" in src or "NWDT" in header.upper():
        return "NWDT"
    return "DT"


def _kind(heading: str, header: str, k: int) -> str | None:
    """'growth', 'stability', or None if this page does not start an appendix table."""
    h, hd = heading.upper(), re.sub(r"\s+", " ", header.upper())
    if re.search(r"STABILITY", h) or re.search(r"CORE\s*CAPITAL|\bNPL\b|\(CCA\)", hd):
        return "stability" if k in (5, 6, 10, 12) else None
    if re.search(r"PERFORMANCE|GROWTH", h) or ("NAME OF" in hd and re.search(r"TOTAL|ASSET", hd)):
        return "growth" if k in (4, 8) else None
    return None


def _values(kind: str, stype: str, k: int, order: str) -> list | None:
    """Field for each number in a row: 'x' (this year), 'x@prev' (last year) or None."""
    if kind == "growth":
        fields, per = GROWTH_ORDER, k // 4
    else:
        per = 2 if k in (10, 12) else 1
        n = k // per
        fields = [f for f in STABILITY_ORDER[stype] if n == 6 or f != "liquidity_ratio"]
    if per not in (1, 2) or len(fields) * per != k:
        return None
    out = []
    for f in fields:
        slots = [None] * per
        cur, prev = (per - 1, per - 2) if order == "asc" else (0, 1)
        slots[cur] = f
        if per == 2:
            slots[prev] = f"{f}@prev"
        out += slots
    return out


def scan(year: int, min_rows: int = 3, min_section_rows: int = 20, diagnose: bool = False) -> dict:
    idx_path = INTERIM / str(year) / "index.csv"
    if not idx_path.exists():
        sys.exit(f"Run `python -m sacco_ews.extract dump --year {year}` first.")
    idx = pd.read_csv(idx_path)
    with pdfplumber.open(report_pdf(year)) as pdf:
        n_pages = len(pdf.pages)
        texts = {p: (pdf.pages[p - 1].extract_text() or "") for p in sorted(idx["page"].unique())}

    sections, cur, diag = [], None, []
    for page in sorted(idx["page"].unique()):
        if page < n_pages * 0.45:
            continue
        best = _best_table(year, idx[idx["page"] == page])
        if best is None or best[0][0] < min_rows:
            if cur and page > cur["pages"][-1] + 1:
                cur = None
            continue
        (n_good, _), tid, df, k = best
        header = _header_text(df)
        page_text = texts.get(page, "")
        heading = _heading(page_text)
        kind = _kind(heading, header, k)
        sample = [" | ".join(c for c in r if c.strip()) for r in df.astype(str).values.tolist() if parse_row(r)][:2]
        diag.append({"page": int(page), "table": tid, "numbers_per_row": int(k), "rows": int(n_good),
                     "heading": heading, "kind": kind, "header": re.sub(r"\s+", " ", header)[:400],
                     "sample": sample})

        continuing = (cur is not None and page == cur["pages"][-1] + 1 and k == cur["n_values"]
                      and (not heading or heading == cur["heading"]))
        if continuing and (kind in (None, cur["kind"])):
            cur["pages"].append(int(page)); cur["table_ids"].append(tid)
            continue
        if kind is None:
            cur = None
            continue
        stype = _type_from(heading, header, page_text)
        values = _values(kind, stype, k, _year_order(header or page_text))
        if values is None:
            print(f"  {year} p{page}: {kind} table with {k} numbers per row does not match the known layout; skipped")
            cur = None
            continue
        check = find_metrics(header)
        cur = {"kind": kind, "sacco_type": stype, "heading": heading or (cur or {}).get("heading", ""),
               "header": re.sub(r"\s+", " ", header)[:300], "header_measures": check,
               "pages": [int(page)], "table_ids": [tid], "n_values": int(k), "values": values,
               "unit_factor": _units(header + " " + page_text[:1500]) if kind == "growth" else 1.0}
        if kind == "stability" and "liquidity_ratio" in values and "liquidity_ratio" not in check:
            cur["note"] = "Six measures per year but no 'liquidity' in the header; check the column order."
        sections.append(cur)

    for s in sections:
        frames, bad = [], []
        for tid in s["table_ids"]:
            df = pd.read_csv(INTERIM / str(year) / "tables" / f"{tid}.csv", header=None, dtype=str).fillna("")
            g, b = parse_table(df, s["n_values"])
            frames.append(g); bad += [dict(x, table_id=tid) for x in b]
        rows = pd.concat(frames).drop_duplicates("rank")
        ranks = sorted(rows["rank"])
        s["rows"] = len(rows)
        s["rank_gaps"] = [r for r in range(1, max(ranks) + 1) if r not in set(ranks)] if ranks else []
        s["rows_not_read"] = bad
        if s["kind"] == "growth":
            col = f"v{s['values'].index('total_assets')}"
            med = rows[col].median()
            s["median_total_assets_printed"] = round(float(med), 2)
            # Decide units from the size of the numbers: a typical regulated SACCO holds
            # KSh 0.1-2 billion, i.e. 100-2,000 if printed in millions, 0.1-2 if in billions.
            header_factor = s["unit_factor"]
            s["unit_factor"] = 1000.0 if med < 20 else 1.0
            if s["unit_factor"] != header_factor:
                s["note"] = (f"Page text suggested {'billions' if header_factor == 1000 else 'millions'} but the median "
                             f"total assets printed is {med:,.2f}, so the figures are read as KSh "
                             f"{'billions' if s['unit_factor'] == 1000 else 'millions'}.")

    small = [s for s in sections if s["rows"] < min_section_rows]
    for s in small:
        print(f"  {year} pages {s['pages'][0]}-{s['pages'][-1]}: only {s['rows']} SACCOs, not an appendix; ignored")
    sections = [s for s in sections if s["rows"] >= min_section_rows]

    with open(INTERIM / str(year) / "scan_pages.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(diag, f, sort_keys=False, allow_unicode=True, width=160)
    if diagnose:
        print(f"\n##### {year}: candidate pages #####")
        for d in diag:
            print(f"p{d['page']} {d['table']} n={d['numbers_per_row']} rows={d['rows']} kind={d['kind']} | {d['heading']}")
            print(f"   header : {d['header'][:300]}")
            for smp in d["sample"]:
                print(f"   row    : {smp[:200]}")

    keep = ["kind", "sacco_type", "heading", "header", "header_measures", "pages", "table_ids", "n_values",
            "values", "unit_factor", "median_total_assets_printed", "rows", "rank_gaps", "note", "rows_not_read"]
    out = {"year": year, "sections": [{k: s[k] for k in keep if k in s} for s in sections],
           "events": _events(year, idx), "renames": _renames(year, idx)}
    AUTO.mkdir(parents=True, exist_ok=True)
    with open(AUTO / f"{year}.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, sort_keys=False, allow_unicode=True, width=120)
    _report(out)
    return out


def _events(year: int, idx: pd.DataFrame) -> list[dict]:
    """SACCOs that stopped regulated business, with the reason."""
    events = []
    for r in idx.itertuples():
        if r.strategy != "lines":
            continue
        df = pd.read_csv(INTERIM / str(year) / "tables" / f"{r.table_id}.csv", header=None, dtype=str).fillna("")
        head = " ".join(df.iloc[0]).upper()
        if "REASON" not in head or not re.search(r"REVOC|CEASE|WITHDRAW|RENEW|PARTICULAR|NAME", head):
            continue
        for _, row in df.iloc[1:].iterrows():
            cells = [c.strip() for c in row.tolist() if c.strip()]
            if len(cells) < 2 or cells[0].lower().startswith("source"):
                continue
            name = re.split(r"\bP\.?\s*O\.?\s*Box\b|\bBox\b", cells[0], flags=re.I)[0].strip(" ,")
            reason = cells[-1]
            events.append({"name": name, "event": "voluntary_exit" if re.search(VOLUNTARY, reason) else "revoked",
                           "reason": reason[:200], "page": int(r.page)})
    return events


def _renames(year: int, idx: pd.DataFrame) -> list[dict]:
    """Appendix tables listing OLD NAME | CS/NO | NEW NAME (e.g. the 2017 report)."""
    out = []
    for r in idx.itertuples():
        df = pd.read_csv(INTERIM / str(year) / "tables" / f"{r.table_id}.csv", header=None, dtype=str).fillna("")
        head = " ".join(" ".join(df.iloc[i]) for i in range(min(2, len(df)))).upper()
        if not ("OLD NAME" in head and "NEW NAME" in head):
            continue
        for _, row in df.iterrows():
            cells = [c.strip() for c in row.tolist() if c.strip()]
            if len(cells) >= 3 and re.match(r"^\d{1,3}$", cells[0]):
                cells = cells[1:]
            if len(cells) >= 3 and re.match(r"^\d{3,6}$", cells[1]) and "NAME" not in cells[0].upper():
                out.append({"old_name": cells[0], "new_name": cells[2], "cs_no": cells[1]})
    return [dict(t) for t in {tuple(d.items()) for d in out}]


def _report(out: dict) -> None:
    y = out["year"]
    print(f"\n{y}: {len(out['sections'])} SACCO sections, {len(out['events'])} exits, "
          f"{len(out['renames'])} listed name changes")
    for s in out["sections"]:
        gaps = s["rank_gaps"]
        years = "2 years" if any("@prev" in str(v) for v in s["values"]) else "1 year"
        print(f"  {s['kind']:9s} {s['sacco_type']:4s} pages {s['pages'][0]}-{s['pages'][-1]}  "
              f"{s['rows']:4d} SACCOs  {len(s['rows_not_read'])} rows not read  rank gaps: "
              f"{gaps[:6]}{'...' if len(gaps) > 6 else ''}  ({years})")
        print(f"            {[v for v in s['values'] if v and '@' not in v]}  x{s['unit_factor']:g}")
        if s.get("note"):
            print(f"            NOTE: {s['note']}")
    for e in out["events"]:
        print(f"  exit: {e['name'][:45]:45s} {e['event']}")
    print(f"  -> config/auto/{y}.yaml")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--diagnose", action="store_true", help="print every candidate page's header and rows")
    a = ap.parse_args(argv)
    years = sorted(int(p.name) for p in INTERIM.iterdir() if p.is_dir() and p.name.isdigit()) if a.all else [a.year]
    if not years or years == [None]:
        sys.exit("Give --year <y> or --all.")
    for y in years:
        scan(y, diagnose=a.diagnose)


if __name__ == "__main__":
    main()
