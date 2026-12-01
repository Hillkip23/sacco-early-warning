"""Read ranked SACCO rows by sequence, not by column position.

SASRA appendix tables look like: rank | name | v1 | v2 | ... with blank spacer columns
that move from page to page and year to year. Reading each row as
"rank, then the name, then the numbers in order" is robust to that.
"""

from __future__ import annotations

import re

import pandas as pd

from .clean import to_number

_RANK = re.compile(r"^\d{1,3}$")
_RANK_NAME = re.compile(r"^(\d{1,3})\s+([A-Za-z].*)$")
_NUM = re.compile(r"^\(?-?\s?\d[\d,]*\.?\d*%?\)?$")


def is_value(token: str) -> bool:
    t = token.strip()
    return t in {"-", "–", "—"} or bool(_NUM.match(t.replace(" ", "")))


def _tokens(cells: list[str]) -> list[str]:
    """Split cells holding several numbers ("7.40 7.97") and rejoin "- 25.60%"."""
    out = []
    for c in cells:
        if is_value(c):
            out.append(c)
            continue
        parts = c.split()
        if parts and all(is_value(p) for p in parts):
            i = 0
            while i < len(parts):
                if parts[i] in {"-", "–"} and i + 1 < len(parts) and parts[i + 1][0].isdigit():
                    out.append("-" + parts[i + 1]); i += 2
                else:
                    out.append(parts[i]); i += 1
        else:
            out.append(c)
    return out


def parse_row(cells: list[str]) -> tuple[int, str, list[str]] | None:
    """Return (rank, name, value tokens) for a data row, or None for headers/notes."""
    cells = [str(c).strip() for c in cells if str(c).strip() not in {"", "nan"}]
    if len(cells) < 2:
        return None
    m = _RANK_NAME.match(cells[0])
    if m:
        rank, rest = int(m.group(1)), [m.group(2)] + cells[1:]
    elif _RANK.match(cells[0]):
        rank, rest = int(cells[0]), cells[1:]
    else:
        return None
    name_parts = []
    while rest and not is_value(rest[0]):
        name_parts.append(rest.pop(0))
    if not name_parts:
        return None
    return rank, " ".join(name_parts), _tokens(rest)


def parse_table(df: pd.DataFrame, n_values: int) -> tuple[pd.DataFrame, list[dict]]:
    """Rows with exactly n_values numbers -> DataFrame(rank, raw_name, v0..vn). Others are logged."""
    good, bad = [], []
    for i, row in df.iterrows():
        parsed = parse_row(row.tolist())
        if parsed is None:
            continue
        rank, name, vals = parsed
        if len(vals) == n_values:
            good.append([rank, name] + [to_number(v) for v in vals])
        else:
            bad.append({"row": int(i), "rank": rank, "name": name, "n_values": len(vals),
                        "expected": n_values, "values": " ".join(vals)[:120]})
    cols = ["rank", "raw_name"] + [f"v{i}" for i in range(n_values)]
    return pd.DataFrame(good, columns=cols), bad


def modal_value_count(df: pd.DataFrame) -> int | None:
    counts = [len(p[2]) for p in (parse_row(r.tolist()) for _, r in df.iterrows()) if p]
    return max(set(counts), key=counts.count) if counts else None
