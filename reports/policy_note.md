# Seeing SACCO trouble a year early: what the public data can and cannot do

*Policy note · Hillary Cheruiyot, Tokim Analytics · December 2026*

## The question
If you only had SASRA's published Sacco Supervision Annual Reports up to this year, could you pick out the
SACCOs that meet the capital minimum today but will fall below it next year?

## What we did
We extracted every per-SACCO table from the 2017–2025 reports and linked 412 SACCOs across years, including
name changes. Total assets in our data for 2025 are KSh 1,210.5bn, against SASRA's published KSh 1,210.7bn.
A SACCO counts as "in distress" if its core capital is below the legal minimum (10% of assets for
deposit-taking SACCOs, 8% for non-withdrawable SACCOs), its core capital is negative, or its licence was
revoked. We then tested, year by year, whether earlier data could predict new cases.

## What we found
1. **Compliance has improved sharply.** Deposit-taking SACCOs below the minimum fell from 12.3% (2021) to
   2.8% (2025); non-withdrawable SACCOs from 56.7% to 14.5%. 31 SACCOs remained below the minimum in 2025.
2. **Distress is persistent.** Most SACCOs below the minimum in one year were below it the year before.
   Improvement comes from SACCOs climbing out slowly, not from a lack of new problems.
3. **New failures are rare:** 13 compliant SACCOs fell below the minimum the following year between 2021
   and 2025, between 0.3% and 1.9% of compliant SACCOs a year.
4. **They take two forms.** In the most recent four cases, two SACCOs were already close to the line and
   slipped under it. Two had comfortable capital (around 14% and 34%) and lost most or all of it within one
   year, with nothing in the previous year's ratios to suggest it.
5. **No statistical model can yet be shown to work on public data.** With four new cases in the test years,
   every method's accuracy interval includes pure chance. A simple rule (how close a SACCO's capital is to the
   minimum) did as well as machine learning.

## What it means
- **For SACCO boards:** track capital headroom (core capital above the minimum) every quarter, not only at
  year end. Test it against the largest single exposures: a big borrower group, an employer that stops
  remitting deductions, or one large investment. Those are the losses that cause sudden collapses.
- **For members and delegates:** at the AGM, ask how many points of headroom the SACCO has, and what would
  happen to it if the largest loans or investments went bad.
- **For SASRA and policymakers:** quarterly, per-SACCO publication of core capital and non-performing loan
  ratios, even with a lag, would make public early warning possible. Annual data, published months after
  year end, can show who is near the line but cannot see a sudden collapse coming.

## Limits
Public annual data only, 2021–2025 for capital ratios. Recent reports print non-withdrawable SACCO figures in
KSh billions to two decimals, which is too coarse for growth rates at small SACCOs; we leave those out. Exits
with no recorded licence revocation are not counted as failures. This is a study of published figures, not a
supervisory rating or an assessment of any individual SACCO.

*Code and method: [github.com/Hillkip23/sacco-early-warning](https://github.com/Hillkip23/sacco-early-warning) · Contact: info@tokim.co.ke*
