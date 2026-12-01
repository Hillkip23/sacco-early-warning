"""Run the whole real-data pipeline in one go (works on Windows, no make needed).

    python -m sacco_ews.run            # extract (new reports only) -> scan -> panel -> model -> charts
    python -m sacco_ews.run --fresh    # re-extract every report
    python -m sacco_ews.run --demo     # synthetic data instead
"""

import argparse
import re

from . import build_panel, demo_data, eda, extract, model, scan
from .paths import INTERIM, RAW


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="re-extract tables from every PDF")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data")
    a = ap.parse_args(argv)

    if a.demo:
        demo_data.main()
        model.run(demo=True)
        eda.run(demo=True)
        return

    years = sorted(int(m.group(1)) for p in RAW.glob("sasra_supervision_*.pdf")
                   if (m := re.match(r"sasra_supervision_(\d{4})\.pdf$", p.name)))
    if not years:
        raise SystemExit(f"No reports in {RAW}. Save them as sasra_supervision_<year>.pdf")
    print(f"Reports found: {years}\n")
    for y in years:
        if a.fresh or not (INTERIM / str(y) / "index.csv").exists():
            print(f"--- extracting {y} (a few minutes per report) ---")
            extract.dump(y)
    print("\n=== Finding the SACCO tables in each report ===")
    for y in years:
        scan.scan(y)
    print("\n=== Building the panel ===")
    build_panel.build()
    print("\n=== Model ===")
    model.run()
    eda.run()
    print("\nDone. Open the dashboard with: streamlit run app/app.py")


if __name__ == "__main__":
    main()
