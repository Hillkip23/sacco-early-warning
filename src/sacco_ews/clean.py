"""Cleaning helpers: numbers as printed in SASRA tables, and SACCO names across years."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

_NUM_RE = re.compile(r"[^0-9.\-]")

# Words that vary between years and add nothing to identity.
_NAME_NOISE = [
    r"\bSAVINGS\s*(AND|&)\s*CREDIT\s*CO-?OPERATIVE\s*SOCIETY\b",
    r"\bCO-?OPERATIVE\b",
    r"\bSOCIETY\b",
    r"\bSACCO\b",
    r"\bS\.?A\.?C\.?C\.?O\.?\b",
    r"\bLIMITED\b",
    r"\bLTD\.?\b",
    r"\bDT\b",
    r"\bNWDT\b",
    r"\bDEPOSIT\s*TAKING\b",
    r"\bREGULATED\b",
    r"\bTHE\b",
]


def to_number(value) -> float:
    """Parse a printed figure: '1,234.5', '(1,234)', '12.5%', '-', '' -> float or NaN.

    Brackets mean negative, as in financial statements. A lone dash means nil/missing.
    """
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    s = str(value).strip()
    if s in {"", "-", "–", "—", "n/a", "N/A", "NA", "nil", "Nil"}:
        return np.nan
    negative = s.startswith("(") and s.endswith(")")
    s = s.replace("−", "-").replace("–", "-")
    s = _NUM_RE.sub("", s)
    if s in {"", "-", ".", "-."}:
        return np.nan
    # Guard against stray hyphens inside numbers from line wraps.
    if s.count("-") > 1 or (s.count("-") == 1 and not s.startswith("-")):
        s = s.replace("-", "")
    try:
        x = float(s)
    except ValueError:
        return np.nan
    return -abs(x) if negative else x


def numeric_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].map(to_number)
    return out


def normalise_name(name: str) -> str:
    """Upper-case key for matching: drop legal suffixes, punctuation and extra spaces."""
    if not isinstance(name, str):
        return ""
    # Drop dots first so "D.T." and "LTD." match "DT" and "LTD".
    s = name.upper().replace(".", "").replace("&", " AND ")
    s = re.split(r"\bP\s*O\s*BOX\b|\bBOX\b", s)[0]  # drop postal addresses
    for pat in _NAME_NOISE:
        s = re.sub(pat, " ", s)
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_name_map(
    names_by_year: dict[int, list[str]],
    overrides: dict[str, str] | None = None,
    threshold: int = 92,
) -> pd.DataFrame:
    """Give every printed name a stable sacco_id across years.

    Exact matches on the normalised key first, then fuzzy matching (token_sort_ratio)
    against names already seen. `overrides` maps a raw name to a canonical name and
    always wins. Returns one row per (year, raw_name) with the match score, so weak
    matches can be reviewed by hand.
    """
    overrides = {normalise_name(k): normalise_name(v) for k, v in (overrides or {}).items()}
    canon: dict[str, str] = {}  # key -> canonical key
    compact: dict[str, str] = {}  # key without spaces -> key
    rows = []
    digits = lambda s: re.findall(r"\d+", s)  # noqa: E731
    for year in sorted(names_by_year):
        # Keys printed in the same report are different SACCOs: never merge them by fuzzy match.
        same_year = {normalise_name(r) for r in names_by_year[year]}
        used = {canon[k] for k in same_year if k in canon}
        for raw in names_by_year[year]:
            key = normalise_name(raw)
            if not key:
                continue
            method, score = "exact", 100.0
            if key in overrides:
                target, method = canon.get(overrides[key], overrides[key]), "override"
                canon.setdefault(target, target)
            elif key in canon:
                target = canon[key]
            elif key.replace(" ", "") in compact:  # "EGERT ON U NIVERSITY" = "EGERTON UNIVERSITY"
                target, method = canon[compact[key.replace(" ", "")]], "spacing"
            else:
                choices = [c for c in canon if canon[c] not in used and digits(c) == digits(key)]
                match = process.extractOne(key, choices, scorer=fuzz.token_sort_ratio) if choices else None
                if match and match[1] >= threshold:
                    target, score, method = canon[match[0]], float(match[1]), "fuzzy"
                else:
                    target, method = key, "new"
            canon[key] = target
            compact.setdefault(key.replace(" ", ""), key)
            used.add(target)
            rows.append({"year": year, "raw_name": raw, "key": key, "canonical": target,
                         "method": method, "score": score})
    df = pd.DataFrame(rows)
    if df.empty:
        return df.assign(sacco_id=pd.Series(dtype=str))
    ids = {c: f"S{i:04d}" for i, c in enumerate(sorted(df["canonical"].unique()), 1)}
    df["sacco_id"] = df["canonical"].map(ids)
    return df


def title_case(key: str) -> str:
    """Readable display name from a normalised key."""
    small = {"AND", "OF"}
    return " ".join(w.capitalize() if w not in small else w.lower() for w in key.split())
