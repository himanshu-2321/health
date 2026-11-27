# Docs Error Audit — What Was Wrong in 00–09 and What Changed

Audited: `docs/00–09 + README` vs `books/Repo.pdf` + `books/Personalized_Multimodal_AI_Health_Screening_Expanded_Final_Year_Report.pdf` + live web sources (Oct 2026). Books are source of truth for safety/burden. Web confirms LINK-HF, POTS criteria, WESAD/PPG-DaLiA, dehydration.

**Rule applied:** clinical findings cited; software futures are hypotheses/targets, never results. No global POTS/dehydration death totals. CVD deaths ≠ HF deaths.

---

## E1 — SQI bounds inconsistent [FIXED in Parts A/B + patch 00,02,03]

- Where: `00 §6` `kurtosis_bounds [1.5,5.0] / skewness [-1.0,1.0]` vs `02 §3` `K 2.0–4.5 / S 0.0–1.2` vs `03 Alg.1` `[1.5–5.0] / [-0.5–1.2]`.
- Why wrong: three sources of truth → unimplementable. Builder guesses.
- Fix: unified — kurtosis **accept [1.5,5.0], ideal [2.0,4.5]**; skewness **accept [-0.5,1.2], ideal [0.0,1.2]**; `PI<0.2%` fail; `motion Var/1.5`; `missing>20%` fail; `Q≥0.60` adequate. Patched into `config.yaml` in Part A + code in Part B Task 6. Apply same edit to 00/02/03.
- Source: morphology leptokurtic clean PPG; code fallback `1-|K-3|/3` already assumed accept range.

## E2 — LINK-HF cited without limitations [FIXED + patch 01,02,05,09]

- Where: `01 §1.4`, `05 §1` say `76–88% sens, 85% spec, 6.5d lead` with no cohort caveats.
- Missing: `n=100, 68.4±10.2y, 98% male veterans, 4 VA hospitals, VitalConnect chest patch → PhysIQ cloud, HR/HRV/RR/activity/posture/sleep, 35 unplanned (24 HF), 10-day window 76.0%@84.8% AUC0.86 vs event-specific 87.5%@86.0% AUC0.89, median 6.5d IQR4.2–13.7 mean10.4d, HFrEF-majority, 5 events excluded for missing data, no treatment-change tested`.
- Fix: replace every LINK-HF paragraph with the full sentence in Part C Global Constraints + add `Limitations:` bullet. Books already do this — docs must match books.
- Source: Stehlik et al. Circ HF 2020 + AHA newsroom + Utah press (verified Oct 2026).

## E3 — HF burden/death phrasing risks CVD conflation [FIXED + patch 01,09]

- Where: `01 §1.1` `56.0M worldwide (GBD 2023)` ok, but `6.7M US + 425,000 deaths annually` with no year/method; nearby CVD totals invite misread.
- Fix: `56.0M (95% UI 49.9–62.2M) GBD 2023, 204 countries, 24.9M in 1990, YLDs 5.33M` + `HF STATS 2025: ~6.7M US adults, 425,147 contributing deaths in 2022 (~45% US CV deaths), lifetime risk 24%` + explicit `WHO 19.8M CVD deaths 2022 and GBD 19.2M CVD 2023 are NOT HF deaths; 1-y HF case fatality 4–45% avg ~33%`. Do not stitch GBD2021 (55.5M) + GBD2023 into one series.
- Source: JAMA Cardiol GBD2023 HF (Sep 2026) + books Ch.2 + HF STATS 2025.

## E4 — POTS nuances missing [FIXED + patch 01,02,03]

- Where: `01 §1.2` lists `≥30bpm/≥40bpm + no hypotension + 3 months` — correct but incomplete.
- Missing: `sustained = ≥2 readings ≥1min apart; supine floor 60bpm (55→90 needed, Canadian); morning test best; active-stand Δ < tilt Δ so repeat if suspicion high; transient initial OH ok; exclusions anemia/dehydration/fever/meds/deconditioning`.
- Fix: add bullet + `ΔHR_ortho` code comment in Part B Task 9 already enforces `MET<2.0` + `120..600s` window (skips 0–60s baroreflex spike).
- Source: 2015 HRS + 2019 NIH + 2020 Canadian + 2025 Lau et al. review (verified).

## E5 — Dehydration presented too definitively [FIXED + patch 01,02,05]

- Where: risk-head tables imply wearable dehydration diagnosis.
- Fix: every dehydration section gets `No single wearable gold standard; serum osmolality/USG reference; Sabry proxy = last-drinking-time (3386min, 11 subjects, Ramadan fasting/non-fasting, Shimmer3 GSR+PPG+IMU+temp/pressure; extra-trees lowest MAE, RF fastest, DNN smallest); treat as probabilistic risk; HF fluid-restriction warning — never prescribe intake from score`.
- Source: Sabry et al. Sensors 2022 + MDPI 2024 review (EDA 81–93% but n small) + books §2.7–2.9.

## E6 — H1 `>80% FAR drop` reads as promise [CLARIFIED + patch 05]

- Where: `05 §2.3` `Hypothesis H1: >80% FAR reduction`.
- Fix: keep as hypothesis, add `Primary endpoint FAR<0.2/d; report with 95% CI + patient-days; personalized LSTM-AE F1~89% vs generalized drop and IF AUROC 0.69 heterogeneous support plausibility but do not guarantee`.
- Source: Garssen 2026 (IF 0.69/LOF 0.67) + Altwajre 2025 (personal F1 89.1) + UniTS 2025 (22% gain).

## E7 — Persistence units ambiguous [FIXED in config]

- Where: `00 config` `1440/3/120` with no units; `02 §7` `24h/3 repeats/2h`.
- Fix: Part A config adds `persistence_units: {HF: minutes_24h, POTS: episodes, Dehyd: minutes_2h}`. Patch 00/02/03 to cite units every time.

## E8 — Context bins MET/posture drift [FIXED + patch 00,02]

- Where: `00 MET [0.8–1.0]/[1.0–1.2]/...` vs `02 roll<20°/pitch>60°/steps>60/min` scattered.
- Fix: single table in Part B Task 7. Patch both files to it.

## E9 — Safety language [PATCH ALL 00–09 + enforce in code]

- Find: `detect/diagnose/Attention-Action` without disclaimer.
- Replace with: `elevated risk of deterioration / persistent change from baseline / POTS-compatible pattern` + footer `This is screening decision-support, not diagnosis. Follow care plan. Emergency symptoms → urgent care regardless of score.` Part B Task 10 `natural_language.py` blocklist test enforces.
- Source: books Abstract/Ch.1.4/Ch.2 boxes (correct) — docs must match.

## E10 — TRUE-HF mispositioned [FIXED + patch 01,09]

- Where: implied HF-hospitalization predictor.
- Fix: `TRUE-HF Nature Med 2026: n=217, median 94.5d Apple Watch, transformer daily pVO2 r=0.85 vs CPET, 10% drop → >3× unplanned events. pVO2 ≠ orthostatic/hydration model; not LINK-HF-style admission predictor. Shows consumer data can track physiology if built for HF population.`
- Source: books Ch.2.3 (correct) — propagate to docs.

---

## Patches to apply (surgical, keep diffs small)

1. `00 §3/§6`: SQI bounds → unified; persistence add units; add safety footer.
2. `01 §1.1–1.3`: HF burden → E3 sentence; LINK-HF → E2 full; POTS → E4 bullets; dehydration → E5 box; add `Limitations of LINK-HF for wrist transfer`.
3. `02 §3/§4/§7`: SQI → E1; bins → E8; gates → E7 + safety E9.
4. `03 Alg.1/2`: bounds → E1; epsilon `0.001*(|med|+1)`; add modified-Z 0.6745 note.
5. `04 §1/§2`: WESAD (15, RespiBAN 700Hz + E4 BVP64/EDA4/TEMP4/ACC32, stress/amuse, 80% 3-class/93% stress) + PPG-DaLiA (15, 8 activities, ~2h/subject, ECG truth) + `No single open set has HF+POTS+dehydration; separate sources + domain-shift note`.
6. `05 §2–4`: H1 → E6; splits → GroupKFold+14/14; add Brier + CI rule.
7. `06–08`: import thresholds from config (grep check); NLG → E9; pytest keep verbatim (already correct).
8. `09`: burden → E3; refs keep IEEE; viva Q1–Q4 add `60bpm floor` + `patch≠wrist` + `osmolality` answers.

After patches: `grep -rn "diagnosed POTS\|detected heart failure\|you are dehydrated" docs/ → zero hits`. `grep -rn "0\.65" src/ --include=*.py | grep -v test | grep -v config → zero hits`.
