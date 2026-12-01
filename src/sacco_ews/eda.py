"""Step 3b: quick exploratory charts for the README and the write-up.

    python -m sacco_ews.eda            # real panel
    python -m sacco_ews.eda --demo     # synthetic panel
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .features import add_distress, add_features, load_model_config
from .paths import DEMO_PANEL, FIGURES, PANEL, ensure_dirs

NAVY, GOLD = "#0B1F3A", "#C9A227"


def run(demo: bool = False) -> None:
    ensure_dirs()
    cfg = load_model_config()
    path = DEMO_PANEL if demo else PANEL
    events = None if demo or not (path.parent / "events.csv").exists() else pd.read_csv(path.parent / "events.csv")
    df = add_distress(add_features(pd.read_csv(path), cfg), cfg, events)
    tag = " (SYNTHETIC)" if demo else ""

    by_year = df.groupby("year").agg(saccos=("sacco_id", "nunique"), distress=("distress", "mean"),
                                     assets=("total_assets", "sum"))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(by_year.index, 100 * by_year["distress"], color=NAVY)
    ax.set(ylabel="% of SACCOs in distress", title=f"SACCOs breaching a ratio, by year{tag}")
    fig.tight_layout(); fig.savefig(FIGURES / "distress_by_year.png", dpi=150); plt.close(fig)

    cols = [c for c in ["core_capital_to_assets", "npl_ratio", "external_borrowing_to_assets"] if df[c].notna().any()]
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3.5))
    axes = [axes] if len(cols) == 1 else axes
    latest = df[df["year"] == df["year"].max()]
    limits = {"core_capital_to_assets": 10, "external_borrowing_to_assets": 25}
    for ax, c in zip(axes, cols):
        ax.hist(latest[c].dropna().clip(-20, 80), bins=30, color=NAVY)
        if c in limits:
            ax.axvline(limits[c], color=GOLD, ls="--", label="Statutory limit")
            ax.legend()
        ax.set(title=c.replace("_", " ").capitalize(), xlabel="%")
    fig.suptitle(f"Distribution in {int(df['year'].max())}{tag}")
    fig.tight_layout(); fig.savefig(FIGURES / "ratio_distributions.png", dpi=150); plt.close(fig)

    print(by_year.round(3).to_string())
    print(f"Charts -> {FIGURES}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    run(ap.parse_args().demo)
