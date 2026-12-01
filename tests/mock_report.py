"""Build a small PDF laid out like a SASRA Supervision Annual Report, for tests."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

N_DT, N_NWDT = 40, 20


def _page(pdf, rows, title=None, height=11):
    fig, ax = plt.subplots(figsize=(22, height))
    ax.axis("off")
    if title:
        fig.text(0.03, 0.97, title, fontsize=9)
    if rows:
        t = ax.table(cellText=rows, loc="upper center")
        t.auto_set_font_size(False)
        t.set_fontsize(6)
        t.auto_set_column_width(col=list(range(len(rows[0]))))  # no text spilling across borders
        t.scale(1, 1.1)
    pdf.savefig(fig)
    plt.close(fig)


def _filler(pdf, text):
    fig = plt.figure(figsize=(22, 11))
    fig.text(0.05, 0.9, text, fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)


def _spaced(values):
    """Insert blank spacer cells between values, like the real report."""
    out = []
    for v in values:
        out += [v, ""]
    return out[:-1]


def write_mock(path, year, drop=(), exits=(), rename=None):
    """drop: DT ranks missing from this year's report. exits: (name, reason) rows for the exit table."""
    prev = year - 1
    dt = [i for i in range(1, N_DT + 1) if i not in drop]
    rename = rename or {}
    nm = lambda i: rename.get(i, f"ALPHA {i} DT")  # noqa: E731
    with PdfPages(path) as pdf:
        _filler(pdf, f"THE SACCO SUPERVISION ANNUAL REPORT, {year}")
        ex = [["Particular details of the SACCO society", "Type of business", "Latest known physical location",
               "Reasons for revocation"]]
        ex += [[f"{n} SACCO Society Ltd P.O Box 735 - 10300, Kerugoya", "Deposit-taking SACCO business",
                "Kerugoya", r] for n, r in exits]
        ex += [["Source: SASRA Database", "", "", ""]]
        _page(pdf, ex, f"Table 7: List of SACCO Societies which ceased to undertake Regulated SACCO business {year}", 4)
        for i in range(3):
            _filler(pdf, f"Chapter {i + 1} narrative text about the SACCO industry.")

        head = ["", "NAME OF DT-SACCO SOCIETY"] + _spaced(
            ["TOTAL ASSETS (KSHS.", "", "TOTAL DEPOSITS", "", "GROSS LOANS (KSHS.", "", "TOTAL INCOME (KSHS.", ""])
        unit = ["", ""] + _spaced(["BILLIONS)", "", "(KSHS. BILLIONS)", "", "BILLIONS)", "", "BILLIONS)", ""])
        yrs = ["", ""] + _spaced([str(prev), str(year)] * 4)

        def dt_row(i):
            a = 70 / i * 1.1 ** (year - 2024)  # this year; previous year = a / 1.1, as in last year's report
            p = a / 1.1
            return [str(i), nm(i)] + _spaced(
                [f"{p:.2f}", f"{a:.2f}", f"{p * 0.7:.2f}", f"{a * 0.7:.2f}",
                 f"{p * 0.75:.2f}", f"{a * 0.75:.2f}", f"{p * 0.13:.2f}", f"{a * 0.13:.2f}"])

        first, rest = dt[:25], dt[25:]
        _page(pdf, [head, unit, yrs, ["LARGE TIERED (SIZED) DT-SACCOs BY TOTAL ASSETS"] + [""] * (len(head) - 1)]
              + [dt_row(i) for i in first], "APPENDIX III: GROWTH PERFORMANCE INDICATORS FOR DT-SACCOs")
        _page(pdf, [dt_row(i) for i in rest])  # continuation page: no header

        sh = ["", "NAME OF THE DT-SACCO"] + _spaced(
            ["CORE CAPITAL TO TOTAL ASSET (CCA)", "", "CORE CAPITAL TO TOTAL DEPOSITS (CCD)", "",
             "INSTITUTIONAL CAPITAL TO TOTAL ASSETS (ICA)", "", "EXTERNAL BORROWING TO TOTAL ASSETS", "",
             "NPL RATIO", ""])
        std = ["", "PRESCRIBED STANDARDS"] + _spaced(["MINIMUM 10%", "", "MINIMUM 8%", "", "MINIMUM 8%", "",
                                                       "MAXIMUM 25%", "", "-", ""])
        yrs5 = ["", ""] + _spaced([str(prev), str(year)] * 5)

        def st_row(i):
            cca = 6.0 if i in (7, 30) else 15 + (i % 5)
            return [str(i), nm(i)] + _spaced(
                [f"{cca + 0.5:.2f}%", f"{cca:.2f}%", f"{cca * 1.3:.2f}%", f"{cca * 1.25:.2f}%",
                 f"{cca - 3:.2f}%", f"{cca - 2.5:.2f}%", "0.00%", "0.00%", f"{4 + i % 7:.2f}%", f"{5 + i % 6:.2f}%"])

        _page(pdf, [sh, std, yrs5] + [st_row(i) for i in dt],
              "APPENDIX V: FINANCIAL STABILITY INDICES FOR DT-SACCOs")

        nh = ["", "NAME OF NWDT-SACCO SOCIETY"] + _spaced(
            ["TOTAL ASSETS", "", "TOTAL DEPOSITS", "", "GROSS LOANS", "", "TOTAL INCOME", ""])
        nu = ["", ""] + _spaced(["(KSHS. MILLIONS)", "", "(KSHS. MILLIONS)", "", "(KSHS. MILLIONS)", "",
                                 "(KSHS. MILLIONS)", ""])

        def nw_row(i):
            a = 7 / i
            return [str(i), f"BETA {i}"] + _spaced(
                [f"{a * 0.9:.2f}", f"{a:.2f}", f"{a * 0.8:.2f}", f"{a * 0.85:.2f}", f"{a * 0.7:.2f}",
                 f"{a * 0.75:.2f}", f"{a * 0.1:.2f}", f"{a * 0.11:.2f}"])

        _page(pdf, [nh, nu, yrs] + [nw_row(i) for i in range(1, N_NWDT + 1)],
              "APPENDIX IV: GROWTH PERFORMANCE INDICATORS FOR NWDT-SACCOs")

        rh = ["", "NAME OF THE DT-SACCO"] + _spaced(
            ["CORE CAPITAL TO TOTAL ASSET (CCA)", "", "CORE CAPITAL TO TOTAL DEPOSITS (CCD)", "",
             "RETAINED EARNINGS& RESERVES TO CORE CAPITAL", "", "EXTERNAL BORROWING TO TOTAL ASSETS", "",
             "NPL RATIO", ""])

        def nst_row(i):
            cca = 9.0 if i == 4 else 12 + i % 4
            return [str(i), f"BETA {i}"] + _spaced(
                [f"{cca:.2f}%", f"{cca + 0.3:.2f}%", f"{cca * 1.2:.2f}%", f"{cca * 1.2:.2f}%",
                 "60.00%", "61.00%", "0.00%", "0.00%", "3.00%", "4.00%"])

        _page(pdf, [rh, yrs5] + [nst_row(i) for i in range(1, N_NWDT + 1)],
              "APPENDIX VI: FINANCIAL STABILITY INDICES FOR NWDT-SACCOs")
