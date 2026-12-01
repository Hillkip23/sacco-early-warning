### Data
SASRA Sacco Supervision Annual Reports, 2017 to 2025. The per-SACCO appendices are found
automatically in each report (growth indicators from 2017, financial stability indices from
2021); every figure can be traced to its report, page and table in `config/auto/<year>.yaml`.

### What "distress" means
A SACCO is in distress in a year if its **core capital is below the statutory minimum share of
total assets** (10% for deposit-taking SACCOs, 8% for non-withdrawable deposit-taking SACCOs),
if its core capital is negative, or if its licence is revoked.

Breaches of the other ratios (core capital / deposits, institutional capital, retained
earnings, external borrowing) are used as early-warning inputs, not as the definition.

The model predicts **new** distress next year for SACCOs that are fine this year. SACCOs that
disappear from a report without a recorded revocation are not counted: when checked, most were
mergers or name changes. Large asset falls are not counted either.

### How it is tested
Per-SACCO capital ratios are published from 2021, so the model learns from 2021 onwards.
Each year is predicted using only earlier years, the way the model would be used in practice.
Results are pooled across the test years, with a bootstrap 95% confidence interval for AUC.

### How to read a score
The score is the estimated probability of new distress next year. New distress is rare (about
2-3% of healthy SACCOs a year), so most scores are small; the ranking matters more than the
level. The contribution chart shows which measures push a SACCO's score up (red) or down (navy).

### Data quality notes
- Recent reports print non-deposit-taking SACCO figures in KSh billions to two decimals. For a
  small SACCO, a change from 0.09 to 0.08 could be anything from about -5% to -16%, so growth
  rates and money ratios are left blank where rounding makes them unreliable.
- Some SACCOs are missing from a report's tables in a given year; their figures are left blank.

### Limits
Public annual data only, a small number of new distress cases (about 13 in the test years), and
fields that change between report years. This is a screening tool for research, not a
supervisory rating, and it should not be read as a judgement on any individual SACCO.
