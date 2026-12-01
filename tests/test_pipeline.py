"""Tests for cleaning, PDF extraction and panel building.

The extraction test builds a small PDF that looks like a SASRA ranking table, so the
whole extract -> tables.yaml -> panel path is checked without the real reports.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml

from sacco_ews import build_panel, extract
from sacco_ews.clean import build_name_map, normalise_name, to_number
from sacco_ews.features import add_distress, add_features, load_model_config


@pytest.mark.parametrize("raw,expected", [
    ("1,234.5", 1234.5), ("(1,234)", -1234.0), ("12.5%", 12.5), ("-1,013.78%", -1013.78),
    ("-", np.nan), ("", np.nan), (None, np.nan), (42, 42.0), ("KSh 3,000", 3000.0),
])
def test_to_number(raw, expected):
    got = to_number(raw)
    assert (np.isnan(got) and np.isnan(expected)) or got == pytest.approx(expected)


def test_normalise_name_drops_legal_suffixes():
    assert normalise_name("Mwalimu National Sacco Society Ltd") == "MWALIMU NATIONAL"
    assert normalise_name("MWALIMU NATIONAL DT SACCO LIMITED") == "MWALIMU NATIONAL"
    assert normalise_name("Stima D.T. Sacco") == normalise_name("Stima DT Sacco")


def test_name_map_links_years_and_respects_overrides():
    names = {2023: ["Kenya Highlands Sacco Society Ltd", "Imarisha Sacco"],
             2024: ["Kenya Highland Sacco Ltd", "Imarisha Sacco Society Limited", "Kenpipe Sacco"]}
    nmap = build_name_map(names, overrides={"Kenpipe Sacco": "Imarisha"})
    ids = nmap.groupby("key")["sacco_id"].first()
    assert ids["KENYA HIGHLANDS"] == ids["KENYA HIGHLAND"]  # fuzzy match across years
    assert ids["IMARISHA"] == ids["KENPIPE"]  # override wins
    assert nmap["sacco_id"].nunique() == 2


def _ranking_pdf(path, year, n=8, drop=()):
    rows = [["Rank", "Name of Sacco", "Total Assets (KSh M)", "Deposits (KSh M)"]]
    for i in range(1, n + 1):
        if i in drop:
            continue
        assets = 1000 * i * (1.1 if year == 2025 else 1.0)
        rows.append([str(i), f"Alpha {i} Sacco Society Ltd", f"{assets:,.0f}", f"{0.7 * assets:,.0f}"])
    rows.append(["", "Total", "99,999", "88,888"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    fig.text(0.05, 0.95, f"Table 13: Ranking of DT-SACCOs by total assets, {year}")
    ax.table(cellText=rows, loc="center")
    fig.savefig(path)
    plt.close(fig)


def test_extract_and_build_panel(tmp_path, monkeypatch):
    raw, interim, processed, config = (tmp_path / d for d in ("raw", "interim", "processed", "config"))
    for d in (raw, interim, processed, config):
        d.mkdir()
    for mod in (extract, build_panel):
        monkeypatch.setattr(mod, "INTERIM", interim)
    monkeypatch.setattr(extract, "report_pdf", lambda y: raw / f"sasra_supervision_{y}.pdf")
    monkeypatch.setattr(extract, "ensure_dirs", lambda: None)
    monkeypatch.setattr(build_panel, "ensure_dirs", lambda: None)
    monkeypatch.setattr(build_panel, "PROCESSED", processed)
    monkeypatch.setattr(build_panel, "PANEL", processed / "panel.csv")
    monkeypatch.setattr(build_panel, "CONFIG", config)

    _ranking_pdf(raw / "sasra_supervision_2024.pdf", 2024)
    _ranking_pdf(raw / "sasra_supervision_2025.pdf", 2025, drop=(3,))
    idx = extract.dump(2024)
    extract.dump(2025)
    assert "Ranking of DT-SACCOs" in idx["caption"].iloc[0]
    tid = idx.sort_values("sacco_like_rows", ascending=False)["table_id"].iloc[0]

    spec = {"table_ids": [tid], "sacco_type": "DT", "header_rows": 1, "name_col": 1,
            "units": "millions", "columns": {2: "total_assets", 3: "deposits"}}
    cfg = {"years": {2024: {"tables": [spec], "licensed": [dict(spec, columns={})]},
                     2025: {"tables": [spec], "licensed": [dict(spec, columns={})]}}}
    cfg_path = config / "tables.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    panel = build_panel.build(cfg_path)
    assert set(panel["year"]) == {2024, 2025}
    assert "Total" not in set(panel["sacco"])  # subtotal row dropped
    a1 = panel[(panel["sacco"] == "Alpha 1") & (panel["year"] == 2025)]["total_assets"].iloc[0]
    assert a1 == pytest.approx(1100)

    # Alpha 3 is licensed in 2024 and missing in 2025, so it should be an exit.
    feats = add_distress(add_features(panel), load_model_config())
    alpha3 = feats[(feats["sacco"] == "Alpha 3") & (feats["year"] == 2024)].iloc[0]
    assert alpha3["exit_next"]


# ---------- rows copied from the real 2025 report extraction ----------
from sacco_ews import scan as scan_mod  # noqa: E402
from sacco_ews.rows import parse_row  # noqa: E402


def test_parse_real_rows():
    row = ["", "1", "", "MWALIMU NATIONAL DT", "68.89", "", "76.31", "", "52.19", "", "56.51", "", "47.99",
           "", "56.98", "", "9.32", "", "10.75"]
    rank, name, vals = parse_row(row)
    assert (rank, name, len(vals)) == (1, "MWALIMU NATIONAL DT", 8)
    # Broken row: a value wrapped onto the next line leaves "-" in its place.
    taa = ["35", "TAA", "-21.21%", "-19.62%", "- 25.60%", "-", "-12.57%", "-19.91%", "0.00%", "0.00%",
           "9.96%", "12.75%"]
    rank, name, vals = parse_row(taa)
    assert rank == 35 and len(vals) == 10 and to_number(vals[2]) == pytest.approx(-25.6)
    assert np.isnan(to_number(vals[3]))
    # Header and tier rows are not data.
    assert parse_row(["LARGE TIERED (SIZED) DT-SACCOs BY TOTAL ASSETS", ""]) is None
    assert parse_row(["", "", "2024", "2025"]) is None
    # Multi-word names stay whole.
    assert parse_row(["146", "KABARAK UNIVERSITY REGULATED", "21.53%", "22.07%"])[1] == "KABARAK UNIVERSITY REGULATED"


def test_find_metrics_real_headers():
    stab = ("CORE CAPITAL TO TOTAL ASSET (CCA) CORE CAPITAL TO TOTAL DEPOSITS (CCD) INSTITUTIONAL CAPITAL "
            "TO TOTAL ASSETS (ICA) EXTERNAL BORROWING TO TOTAL ASSETS NPL RATIO")
    assert scan_mod.find_metrics(stab) == ["core_capital_to_assets", "core_capital_to_deposits",
                                           "institutional_capital_to_assets", "external_borrowing_to_assets",
                                           "npl_ratio"]
    growth = "NAME OF DT-SACCO SOCIETY TOTAL ASSETS (KSHS. TOTAL DEPOSITS GROSS LOANS (KSHS. TOTAL INCOME (KSHS. BILLIONS)"
    assert scan_mod.find_metrics(growth) == ["total_assets", "deposits", "gross_loans", "total_income"]


def test_scan_and_panel_on_mock_reports(tmp_path, monkeypatch):
    import io
    import contextlib

    from mock_report import write_mock

    raw, interim, processed, config = (tmp_path / d for d in ("raw", "interim", "processed", "config"))
    for d in (raw, interim, processed, config):
        d.mkdir()
    rp = lambda y: raw / f"sasra_supervision_{y}.pdf"  # noqa: E731
    for mod in (extract, scan_mod, build_panel):
        monkeypatch.setattr(mod, "INTERIM", interim)
    for mod in (extract, scan_mod):
        monkeypatch.setattr(mod, "report_pdf", rp)
    monkeypatch.setattr(extract, "ensure_dirs", lambda: None)
    monkeypatch.setattr(build_panel, "ensure_dirs", lambda: None)
    monkeypatch.setattr(scan_mod, "AUTO", config / "auto")
    monkeypatch.setattr(build_panel, "CONFIG", config)
    monkeypatch.setattr(build_panel, "PROCESSED", processed)
    monkeypatch.setattr(build_panel, "PANEL", processed / "panel.csv")

    write_mock(rp(2024), 2024)
    write_mock(rp(2025), 2025, drop=(3, 5), rename={9: "OMEGA DT"}, exits=[
        ("Alpha 3", "Failure to apply for renewal of the authorization"),
        ("Alpha 5", "Voluntary cessation upon the resolution of members to join another Regulated SACCO")])
    with contextlib.redirect_stdout(io.StringIO()):
        for y in (2024, 2025):
            extract.dump(y)
            out = scan_mod.scan(y)
            assert [(s["kind"], s["sacco_type"]) for s in out["sections"]] == [
                ("growth", "DT"), ("stability", "DT"), ("growth", "NWDT"), ("stability", "NWDT")]
        panel = build_panel.build(config / "tables.yaml")

    assert set(panel["year"]) == {2023, 2024, 2025}  # 2023 comes from the 2024 report's previous-year column
    a1 = panel[(panel["sacco"] == "Alpha 1") & (panel["year"] == 2025)].iloc[0]
    assert a1["total_assets"] == pytest.approx(77_000)  # KSh 77.00bn -> millions
    assert a1["core_capital_to_assets"] == pytest.approx(16.0)
    b1 = panel[(panel["sacco"] == "Beta 1") & (panel["year"] == 2025)].iloc[0]
    assert b1["total_assets"] == pytest.approx(7_000)  # "millions" header corrected to billions
    assert b1["sacco_type"] == "NWDT"

    cfg = load_model_config()
    events = pd.read_csv(processed / "events.csv")
    f = add_distress(add_features(panel, cfg), cfg, events)
    row = lambda n, y: f[(f["sacco"] == n) & (f["year"] == y)].iloc[0]  # noqa: E731
    assert row("Alpha 3", 2024)["exit_next"] and row("Alpha 3", 2024)["target"] == 1  # revoked
    assert not row("Alpha 5", 2024)["exit_next"]  # voluntary merger is not distress
    # Alpha 9 renamed to Omega in 2025: same SACCO, shown under its latest name, not an exit.
    assert panel[panel["sacco"] == "Omega"]["year"].tolist() == [2023, 2024, 2025]
    assert "Alpha 9" not in set(panel["sacco"])
    assert not row("Omega", 2024)["exit_next"]
    assert row("Alpha 7", 2025)["distress"]  # 6% core capital < 10% DT minimum
    assert row("Beta 4", 2025)["distress"] == False  # noqa: E712  9.3% passes the 8% NWDT minimum


def test_layouts_from_real_headers():
    """Headers copied from the 2017-2025 reports, including the broken ones."""
    k, v = scan_mod._kind, scan_mod._values
    # 2018-2021: one year, header words scrambled across lines -> fixed order, not header order.
    h2018 = ("NAME OF SACCO TOTAL TOTAL GROSS LOANS (KSHS BILLIONS) TOTAL ASSETS DEPOSITS INCOME (KSHS (KSHS "
             "(KSHS NAME OF SACCO BILLIONS) BILLIONS) BILLIONS)")
    assert k("APPENDIX II: SUMMARY OF THE PERFORMANCE OF DT-SACCOS BY TOTAL ASSETS", h2018, 4) == "growth"
    assert v("growth", "DT", 4, "asc") == ["total_assets", "deposits", "gross_loans", "total_income"]
    assert scan_mod._units(h2018) == 1000.0
    assert scan_mod._units("TOTAL ASSETS (Kshs B) (Kshs B)") == 1000.0  # 2021
    assert scan_mod._units("TOTAL ASSETS (Kshs. M) TOTAL DEPOSITS (Kshs. M)") == 1.0  # 2022 NWDT
    # 2017: header printed sideways, so the text comes out reversed; continuation pages have no heading.
    h2017 = "L A T O T .s h s K ( S T E S S A ) s n o illiM No. NAME OF DT-SACCO"
    assert k("APPENDIX III: SUMMARY OF PERFORMANCE OF DT-SACCOS BY TOTAL ASSET SIZES", h2017, 4) == "growth"
    assert scan_mod._units(h2017) == 1.0
    # 2022+: two years per measure.
    assert v("growth", "NWDT", 8, "asc")[:2] == ["total_assets@prev", "total_assets"]
    # 2024 DT stability header, broken across lines: only "NPL" survives intact.
    h2024 = ("NAME OF DT- SACCO CORE CAPITAL TO CORE CAPITAL TO INSTITUTIONAL EXTERNAL NPL RATIO NAME OF DT- "
             "TOTAL ASSETS TOTAL DEPOSITS CAPITAL TO TOTAL BORROWING TO SACCO (CCA) (CCD) ASSETS (ICA)")
    assert k("APPENDIX V: FINANCIAL STABILITY INDICES FOR DT-SACCOS", h2024, 10) == "stability"
    assert [x for x in v("stability", "DT", 10, "asc") if x and "@" not in x] == [
        "core_capital_to_assets", "core_capital_to_deposits", "institutional_capital_to_assets",
        "external_borrowing_to_assets", "npl_ratio"]
    # 2022: six measures including liquidity; NWDT third measure is institutional capital / core capital.
    six = [x for x in v("stability", "NWDT", 12, "asc") if x and "@" not in x]
    assert six[2] == "retained_earnings_to_core_capital" and six[4] == "liquidity_ratio"
    # Body tables are not appendices.
    assert k("", "Table 41: Number of onsite compliance inspections NO. OF REGULATED SACCOs", 10) is None
    assert k("", "NAME OF THE SACCO SOCIETY CHIEF EXECUTIVE OFFICER & ADDRESSES", 4) is None


def test_rounding_guard_drops_noisy_growth():
    """NWDT figures printed as KSh 0.09bn -> 0.08bn are not a real -11% change."""
    panel = pd.DataFrame({
        "sacco_id": ["S1", "S1", "S2", "S2"], "sacco": ["Small", "Small", "Big", "Big"],
        "year": [2024, 2025, 2024, 2025], "sacco_type": "NWDT",
        "total_assets": [90.0, 80.0, 6940.0, 8090.0], "deposits": [70.0, 60.0, 5880.0, 6790.0],
        "gross_loans": [60.0, 60.0, 6400.0, 7670.0], "money_step": 10.0,  # billions to 2dp
    })
    f = add_features(panel, load_model_config())
    small = f[(f["sacco"] == "Small") & (f["year"] == 2025)].iloc[0]
    big = f[(f["sacco"] == "Big") & (f["year"] == 2025)].iloc[0]
    assert np.isnan(small["asset_growth"])            # 10m step on 90m base: too noisy
    assert big["asset_growth"] == pytest.approx(16.57, abs=0.01)


def test_name_map_spacing_and_latest_name():
    names = {2018: ["EGERTON UNIVERSITY"], 2019: ["EGERT ON U NIVERSITY"], 2020: ["EGERTON UNIVERSITY"]}
    nmap = build_name_map(names)
    assert nmap["sacco_id"].nunique() == 1
    assert "spacing" in set(nmap["method"])
