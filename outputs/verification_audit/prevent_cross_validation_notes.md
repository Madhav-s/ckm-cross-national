# PREVENT cross-validation notes

Date accessed: 2026-05-21

AHA online calculator source: https://professional.heart.org/en/guidelines-and-statements/prevent-calculator

The page embeds `ckm-risk-calculator` with API endpoint `/aha-service/PHDSearch/PreventCalculate`; values in `risk_aha_calc` were collected from that endpoint with the same payload fields used by the page.

Preventr R package: skipped because `Rscript` is not available on this machine, so CRAN installation could not be attempted.

Khan 2024 supplement: the Preventr documentation identifies a complete worked example from Table S25 (female, age 50, SBP 160, BP treatment, TC 200, HDL 45, no statin, diabetes, non-smoker, eGFR 90, BMI 35; 10-year total CVD risk 0.147). No complete worked examples matching the six audit profiles were found, so `risk_khan_supp` is blank for the six-profile table.

Decision rule note: the six-profile validation can confirm agreement with the official AHA calculator. It cannot satisfy the pre-specified 'two external sources' rule unless Preventr or matching Khan supplement profile values become available.
