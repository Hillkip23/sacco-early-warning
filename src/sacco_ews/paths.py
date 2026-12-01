"""Project paths, resolved from the repo root so scripts work from any folder."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
DATA = ROOT / "data"
RAW = DATA / "raw" / "sasra_reports"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
DEMO = DATA / "demo"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"

PANEL = PROCESSED / "panel.csv"
DEMO_PANEL = DEMO / "panel_demo.csv"


def report_pdf(year: int) -> Path:
    """Expected location of a SASRA Supervision Annual Report PDF."""
    return RAW / f"sasra_supervision_{year}.pdf"


def ensure_dirs() -> None:
    for p in (RAW, INTERIM, PROCESSED, DEMO, OUTPUTS, FIGURES):
        p.mkdir(parents=True, exist_ok=True)
