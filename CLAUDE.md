# Working on this repo with Claude Code

Project: early-warning model for Kenyan SACCO distress from SASRA supervision reports.
Owner: Hill. Goal: a portfolio project that reads as problem -> data -> model -> product -> recommendation.

## Rules
- Never publish or commit results from `data/demo/` (synthetic). The app shows a DEMO banner for it.
- Every number in the panel must trace to a table id in `config/tables.yaml`. Don't hand-type figures.
- Validation is out-of-time only. Don't add random train/test splits.
- Keep the README problem-first: results and "what it means" come before code.

## Pipeline
1. PDFs go in `data/raw/sasra_reports/sasra_supervision_<year>.pdf` (2017-2025 so far).
2. `python -m sacco_ews.run` does everything: extract -> scan -> build_panel -> model -> eda.
   Steps can also be run alone: `python -m sacco_ews.extract dump --year <y>`, `python -m sacco_ews.scan --year <y>`,
   `python -m sacco_ews.build_panel`, `python -m sacco_ews.model`.
3. Check the scan printout for each year: 4 sections (growth DT/NWDT, stability DT/NWDT), SACCO counts,
   rank gaps, rows not read. Details per year in `config/auto/<year>.yaml`.
4. If the scanner gets a year wrong, add a manual entry for that year under `years:` in `config/tables.yaml`.
5. Review `data/processed/name_map.csv` (fuzzy rows), `renames.csv` and `events.csv`; fix names in
   `config/name_overrides.csv`.
6. `streamlit run app/app.py`; `pytest` must pass.

## Known facts about the reports (checked 2017-2025)
- Growth appendix: DT from 2017, NWDT from 2021. Column order is always assets, deposits, loans, income;
  one year per measure up to 2021, two years (previous, current) from 2022. 2017 is in KSh millions,
  2017 "loans" are net loans; 2018-2021 billions ("(Kshs B)" in 2021); NWDT 2022-2023 millions.
- Stability appendix (per-SACCO capital ratios) from the 2022 report, which also prints 2021.
  DT: CCA, CCD, ICA, external borrowing, [liquidity 2022 only], NPL. NWDT: CCA, CCD, retained earnings &
  reserves (2022: "institutional capital") / core capital, external borrowing, [liquidity 2022], NPL.
- Headers break across lines, so scan.py assigns measures by this fixed order; the header is only a check.
- The 2017 report lists name changes (OLD NAME | CS/NO | NEW NAME); these feed renames.csv.
- The model trains/tests from 2021 (model_start_year in config/model.yaml); earlier years feed growth features.
- Minimums: DT CCA 10, CCD 8, ICA 8, ext. borrowing max 25; NWDT CCA 8, CCD 5, RCC 50 (2025 prints 5).

## Useful tasks to ask for
- "The scan for <year> shows <problem>; look at the CSVs in data/interim/<year>/tables and fix it."
- "Check panel.csv coverage by year and field and tell me which fields to drop."
- "Fill README Results and reports/policy_note.md from outputs/metrics.json and the figures."
