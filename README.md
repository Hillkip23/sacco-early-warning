# Can public data warn us before a Kenyan SACCO gets into trouble?

**A SACCO capital early-warning study built only on SASRA's public supervision reports, 2017–2025.**

- 412 SACCOs linked across nine annual reports; 2025 assets reconcile to SASRA's total (KSh 1,210.5bn vs 1,210.7bn).
- Capital compliance improved sharply, and new failures are rare (13 in 2021–2025). Half of the recent ones were sudden collapses that annual data could not see.
- No model, machine learning included, could be shown to beat a simple capital-headroom rule. So the dashboard leads with that rule, and the model is labelled experimental.

**Read the study:** [tokim.co.ke/early-warning.html](https://tokim.co.ke/early-warning.html) · **Policy note:** [`reports/policy_note.md`](reports/policy_note.md)

## The problem

Kenya's regulated SACCOs hold over KSh 1.2 trillion of members' money. When one fails,
members usually find out last. The KUSCCO losses, unremitted payroll deductions, and
SACCOs reporting negative capital have all shown how late problems surface.

SASRA publishes a detailed supervision report every year. This project asks a simple
question of that data: **if you only had the reports up to this year, could you have
picked out the SACCOs that got into trouble next year?**

## What I built

| Step | What it does | Code |
|---|---|---|
| 1. Extract | Pulls every table out of each SASRA report PDF and indexes them | `src/sacco_ews/extract.py` |
| 2. Find | Locates the per-SACCO appendices (growth indicators, financial stability indices, exits) and reads each row by sequence, so shifting column layouts don't matter | `scan.py`, `rows.py` |
| 3. Panel | One SACCO-by-year dataset: both years printed in each report, names matched across years, renamed SACCOs detected from matching figures | `build_panel.py` |
| 4. Features | Growth, funding and capital ratios, year-on-year changes, size rank | `features.py` |
| 5. Target | Distress next year: core capital below the legal minimum (10% of assets for DT, 8% for NWDT), negative core capital, or a revoked licence. Mergers, renames and unexplained exits are not counted | `features.py`, `config/model.yaml` |
| 6. Model | Logistic regression and gradient boosting, tested **out of time** (each year predicted only from earlier years) | `model.py` |
| 7. Explain | SHAP contributions for every SACCO's score | `model.py` |
| 8. Dashboard | Capital headroom monitor (rule-based), trends, SACCO profiles, and the model in a labelled experimental tab | `app/app.py` |

## Results

From the SASRA Sacco Supervision Annual Reports 2017–2025: 412 SACCOs linked across years, total assets of
KSh 1,210.5bn in 2025 (SASRA reports KSh 1,210.7bn). Per-SACCO capital ratios are first published for 2021,
so the distress analysis runs from 2021.

**1. Capital compliance has improved a lot.** Share of SACCOs with core capital below the legal minimum
(10% of assets for deposit-taking (DT), 8% for non-withdrawable (NWDT)):

| | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---:|---:|---:|---:|---:|
| DT | 12.3% | 5.6% | 4.0% | 2.8% | 2.8% |
| NWDT | 56.7% | 44.0% | 33.7% | 22.5% | 14.5% |

31 SACCOs were below the minimum (or had negative capital) in 2025.

**2. Distress is persistent.** Most SACCOs below the minimum were already there the year before.

**3. New failures are rare.** Among SACCOs meeting the minimum, the share that fell below it the next year was
1.7% (2021→22), 1.9% (2022→23), 0.3% (2023→24) and 1.0% (2024→25): 13 cases in total, 4 in the test years.

**4. They come in two kinds.** Of the four test-year cases, two were already close to the line
(core capital 8.1% → 7.1% and 9.8% → 2.0%) and two collapsed from comfortable levels within a year
(33.9% → 4.9% and 13.9% → −6.8%). Annual ratios gave no warning of the second kind.

**5. The model cannot be validated on public data.** Out-of-time backtest (train on earlier years, test on
2023–2024):

| Method | AUC | 95% CI |
|---|---:|---|
| Gradient boosting | 0.69 | 0.41–0.90 |
| Logistic regression | 0.64 | — |
| Simple rule: closeness to the capital minimum | 0.63 | 0.05–0.96 |

With four events the intervals span chance, so no method can be shown to work, and none clearly beats the
simple rule. The dashboard therefore leads with a transparent **capital headroom monitor** (how far each SACCO
sits above its minimum, and how fast that is changing). The model is kept as a labelled experimental tab.

![Out-of-time ROC](outputs/figures/roc.png)
![Share below the minimum by year](outputs/figures/distress_by_year.png)

## What this means

- **Close-to-the-line cases are catchable** with a simple headroom watch, a year ahead.
- **Sudden collapses are not visible in annual public data.** Catching them needs quarterly figures and
  asset-quality detail (large exposures, investments, remittance arrears).
- **The policy ask:** quarterly, per-SACCO publication of core capital and NPL ratios would turn a
  one-year-late picture into a usable early-warning signal.

Full note: [`reports/policy_note.md`](reports/policy_note.md).

## Run it

```bash
git clone https://github.com/Hillkip23/sacco-early-warning && cd sacco-early-warning
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Try everything on synthetic data first
python -m sacco_ews.run --demo   # demo data -> model -> charts
streamlit run app/app.py
streamlit run app/app.py -- --public   # sector figures only, no SACCO names (or add ?public=1 to the URL)

# Real data: save the SASRA Supervision Annual Reports as
#   data/raw/sasra_reports/sasra_supervision_<year>.pdf
python -m sacco_ews.run    # extract -> find SACCO tables -> panel -> model -> charts

# Or skip the PDFs: the extracted panel is in data/processed/, so this rebuilds the model and charts
python -m sacco_ews.model
python -m sacco_ews.eda
pytest
```

## Design choices

- **Out-of-time validation only.** Random splits leak the future into training and overstate performance. Every reported number comes from predicting a year the model never saw.
- **New distress only.** A SACCO already breaching a ratio is not an "early" warning. The target counts SACCOs that are compliant this year and in distress next year; already-distressed SACCOs are listed separately.
- **Simple models first.** There are only a few hundred regulated SACCOs, so the logistic model is the baseline and the boosted model has to beat it out of time to be used.
- **Every number traceable.** Each panel value comes from a named table on a named page of a named report (`config/auto/<year>.yaml`), and every name match, rename and exit is logged in `data/processed/`.
- **Exits are not all failures.** SASRA lists the reason each SACCO stopped regulated business. Only recorded licence revocations count as failures; mergers and voluntary exits do not.

## Limits

- Small sample: a few hundred SACCOs and a handful of years, so confidence intervals are wide and are reported.
- Not every SASRA table covers every SACCO, and fields change between years. Coverage by field and year is printed by `build_panel`.
- Annual data only: problems that build up within a year are invisible until the next report.
- This is a screening tool built on public data, not a supervisory rating. It does not use SASRA's confidential returns.

## Data

SASRA Sacco Supervision Annual Reports (public, sasra.go.ke). The raw PDFs are not stored in this repo; the extracted panel is in `data/processed/`.

---

Built by **Hillary Cheruiyot** (MS Mathematical Finance; MS Data Science & Business Analytics, UNC Charlotte) · [Tokim Analytics](https://tokim.co.ke)
