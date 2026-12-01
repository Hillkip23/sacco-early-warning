"""Synthetic SACCO panel so the whole pipeline runs before the real data is extracted.

    python -m sacco_ews.demo_data

Every SACCO is fictional ("Synthetic Sacco 001" ...) and every row is marked
is_synthetic = True. The dashboard shows a DEMO banner when it reads this file.
Never publish results from it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import DEMO_PANEL, ensure_dirs

COUNTIES = ["Nairobi", "Uasin Gishu", "Nandi", "Kericho", "Bomet", "Nakuru", "Kiambu", "Meru",
            "Nyeri", "Kisumu", "Machakos", "Trans Nzoia", "Elgeyo Marakwet", "Mombasa", "Kakamega"]


def generate(n_dt: int = 176, n_nwdt: int = 90, years=range(2018, 2026), seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    years = list(years)
    rows = []
    for i in range(n_dt + n_nwdt):
        kind = "DT" if i < n_dt else "NWDT"
        assets = rng.lognormal(np.log(2500 if kind == "DT" else 400), 1.1)  # KSh millions
        health = rng.normal(0.3, 1.0)
        licensed = True
        county = rng.choice(COUNTIES)
        bias = rng.normal(0, 1)  # persistent quality of management
        for y in years:
            if not licensed:
                break
            shock = rng.normal(0, 0.5) + (rng.random() < 0.04) * rng.normal(-2.5, 0.7)
            if y == 2020:
                shock += rng.normal(-0.3, 0.3)  # common downturn year
            health = 0.75 * health + 0.25 * bias + shock
            growth = 0.10 + 0.04 * health + rng.normal(0, 0.06)
            assets *= max(0.5, 1 + growth)
            core = 14 + 3.0 * health + rng.normal(0, 1.5)
            inst = core - 3 + rng.normal(0, 1.0)
            liq = max(3, 32 + 7 * health + rng.normal(0, 5))
            npl = float(np.clip(7 - 2.5 * health + rng.normal(0, 2), 0.3, 60))
            ext = max(0.0, 6 - 5 * health + rng.normal(0, 3))
            deposits = assets * float(np.clip(0.68 + rng.normal(0, 0.05), 0.4, 0.9))
            loans = assets * float(np.clip(0.74 + 0.02 * health + rng.normal(0, 0.05), 0.4, 0.95))
            income = assets * float(np.clip(0.13 + 0.01 * health + rng.normal(0, 0.01), 0.05, 0.25))
            event = "restricted" if (health < -2.5 and rng.random() < 0.4) else None
            rows.append({
                "sacco_id": f"S{i + 1:04d}", "sacco": f"Synthetic Sacco {i + 1:03d}", "year": y,
                "sacco_type": kind, "county": county,
                "total_assets": round(assets, 1), "deposits": round(deposits, 1),
                "gross_loans": round(loans, 1), "total_income": round(income, 1),
                "core_capital_to_assets": round(core, 2), "institutional_capital_to_assets": round(inst, 2),
                "liquidity_ratio": round(liq, 2) if kind == "DT" else np.nan,
                "npl_ratio": round(npl, 2), "external_borrowing_to_assets": round(ext, 2),
                "licensed": 1, "event": event, "is_synthetic": True,
            })
            if health < -3.0 and rng.random() < 0.5:
                licensed = False  # drops off next year's licensed list
    df = pd.DataFrame(rows)
    # Like real reports, some fields are missing for some SACCOs.
    for c in ["liquidity_ratio", "npl_ratio", "external_borrowing_to_assets"]:
        df.loc[rng.random(len(df)) < 0.08, c] = np.nan
    return df


def main():
    ensure_dirs()
    df = generate()
    df.to_csv(DEMO_PANEL, index=False)
    print(f"Synthetic panel: {df['sacco_id'].nunique()} SACCOs x {df['year'].nunique()} years -> {DEMO_PANEL}")


if __name__ == "__main__":
    main()
