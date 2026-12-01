"""Step 1: pull every table out of a SASRA Supervision Annual Report PDF.

The report layout changes from year to year, so this step does not guess which table
is which. It dumps every table to CSV with an index, and `find` helps you locate the
per-SACCO tables. You then record their pages and columns in config/tables.yaml.

    python -m sacco_ews.extract dump --year 2025
    python -m sacco_ews.extract find --year 2025 --keyword "core capital"
    python -m sacco_ews.extract find --year 2025 --sacco "Mwalimu National"
"""

from __future__ import annotations

import argparse
import re
import sys

import pandas as pd
import pdfplumber

from .clean import normalise_name
from .paths import INTERIM, ensure_dirs, report_pdf

KEYWORDS = [
    "core capital", "institutional capital", "total assets", "deposits", "liquidity",
    "non-performing", "npl", "external borrowing", "gross loans", "total income",
    "rank", "licensed", "restricted", "revoked",
]

# Two table strategies: ruled tables first, then whitespace-aligned text.
_STRATEGIES = [
    {"vertical_strategy": "lines", "horizontal_strategy": "lines"},
    {"vertical_strategy": "text", "horizontal_strategy": "text", "snap_tolerance": 3,
     "join_tolerance": 3, "min_words_vertical": 2, "min_words_horizontal": 1},
]


def _caption(text: str) -> str:
    """Best guess at a table title on the page, e.g. 'Table 13: Ranking of DT-SACCOs ...'."""
    for line in (text or "").splitlines():
        if re.match(r"^\s*(table|appendix|annex)\s*[\dA-Z]", line, re.I):
            return line.strip()[:160]
    return ""


def _clean_table(rows: list[list]) -> pd.DataFrame:
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if r]
    rows = [r for r in rows if any(r)]
    if not rows:
        return pd.DataFrame()
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    df = pd.DataFrame(rows)
    # Drop columns that are empty all the way down.
    return df.loc[:, (df != "").any(axis=0)]


def dump(year: int, first_page: int | None = None, last_page: int | None = None) -> pd.DataFrame:
    """Extract all tables in the report to data/interim/<year>/tables and write index.csv."""
    ensure_dirs()
    pdf_path = report_pdf(year)
    if not pdf_path.exists():
        sys.exit(f"Missing {pdf_path}. Download the SASRA report and save it with that name.")
    out_dir = INTERIM / str(year) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    index, scanned = [], 0
    with pdfplumber.open(pdf_path) as pdf:
        pages = pdf.pages[(first_page or 1) - 1 : last_page or len(pdf.pages)]
        for page in pages:
            pno = page.page_number
            text = page.extract_text() or ""
            if len(text.strip()) < 20:
                scanned += 1
                continue
            caption = _caption(text)
            seen = set()
            for strategy in _STRATEGIES:
                try:
                    tables = page.extract_tables(table_settings=strategy)
                except Exception:  # pdfplumber can fail on odd pages; skip them
                    continue
                for raw in tables:
                    df = _clean_table(raw)
                    if df.shape[0] < 3 or df.shape[1] < 2:
                        continue
                    sig = (df.shape, tuple(df.iloc[0].tolist()))
                    if sig in seen:
                        continue
                    seen.add(sig)
                    tid = f"p{pno:03d}_t{len(seen)}"
                    df.to_csv(out_dir / f"{tid}.csv", index=False, header=False)
                    blob = " ".join(df.astype(str).values.ravel()).lower()
                    index.append({
                        "table_id": tid, "page": pno, "rows": df.shape[0], "cols": df.shape[1],
                        "strategy": "lines" if strategy is _STRATEGIES[0] else "text",
                        "caption": caption,
                        "header": " | ".join(df.iloc[0].astype(str))[:200],
                        "keywords": ", ".join(k for k in KEYWORDS if k in blob or k in text.lower()),
                        "sacco_like_rows": int(df.iloc[:, :3].astype(str).apply(
                            lambda col: col.str.contains("SACCO|Sacco|SOCIETY", regex=True)).any(axis=1).sum()),
                    })
            if seen == set() and "sacco" in text.lower():
                # Keep raw text for pages with names but no detectable table.
                (out_dir / f"p{pno:03d}_text.txt").write_text(text)

    idx = pd.DataFrame(index)
    idx.to_csv(INTERIM / str(year) / "index.csv", index=False)
    print(f"{year}: {len(idx)} tables from {pdf_path.name} -> {out_dir}")
    if scanned:
        print(f"  {scanned} pages had no text layer (scanned). If the tables you need are on "
              "those pages, use the digital copy from sasra.go.ke or OCR them first (see README).")
    if not idx.empty:
        top = idx.sort_values("sacco_like_rows", ascending=False).head(15)
        print("\nTables with the most SACCO-name rows (likely per-SACCO tables):")
        print(top[["table_id", "rows", "cols", "sacco_like_rows", "caption"]].to_string(index=False))
    return idx


def find(year: int, keyword: str | None = None, sacco: str | None = None) -> pd.DataFrame:
    """Search the extracted tables for a keyword or a SACCO name."""
    folder = INTERIM / str(year) / "tables"
    if not folder.exists():
        sys.exit(f"Run `python -m sacco_ews.extract dump --year {year}` first.")
    hits = []
    target = normalise_name(sacco) if sacco else None
    for f in sorted(folder.glob("*.csv")):
        df = pd.read_csv(f, header=None, dtype=str).fillna("")
        blob = " ".join(df.values.ravel())
        if keyword and keyword.lower() not in blob.lower():
            continue
        if target:
            rows = df[df.apply(lambda r: target in normalise_name(" ".join(r)), axis=1)]
            if rows.empty:
                continue
            hits.append({"table_id": f.stem, "match": " | ".join(rows.iloc[0])[:200]})
        else:
            hits.append({"table_id": f.stem, "match": " | ".join(df.iloc[0])[:200]})
    out = pd.DataFrame(hits)
    print(out.to_string(index=False) if not out.empty else "No matches.")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump", help="extract all tables from one year's report")
    d.add_argument("--year", type=int, required=True)
    d.add_argument("--first-page", type=int)
    d.add_argument("--last-page", type=int)
    f = sub.add_parser("find", help="search extracted tables")
    f.add_argument("--year", type=int, required=True)
    f.add_argument("--keyword")
    f.add_argument("--sacco")
    a = ap.parse_args(argv)
    if a.cmd == "dump":
        dump(a.year, a.first_page, a.last_page)
    else:
        find(a.year, a.keyword, a.sacco)


if __name__ == "__main__":
    main()
