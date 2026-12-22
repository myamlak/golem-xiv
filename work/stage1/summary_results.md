# Stage 1 summary against the gates

| Gate | Result | Pass/Fail |
|---|---|---|
| Task 1 pair table convergence (2x grid to 1e-5 Ha) | max 2.03e-6 Ha over 40 widths x 8 mu | pass |
| Task 3 hole variance | Gaussian, H atom, double integral, rotation tests to 1e-11 or better | pass |
| L8 hydrogen, 0.3 kcal/mol (stretched H2+ 2) | correlation exactly 0 (spin factor); short-range PBE exchange error: H -0.009, He+ +4.7, H2+ -1.6..-15.5 kcal/mol | correlation pass; exchange FAIL |
| L9 one pair, 5% (H- 10%) | N=1/cand1: He 0.8%, Li+ 3.5%, Be2+ 4.4%, H2 3.0%, H- 15.4%; cand2: 5-25% errors | N=1/cand1 FAIL on H-; cand2 FAIL |
| Atoms He-Ar, full interaction, mean 5% | N=1 29.3%; cand2 13.4%; cand1 15.9% | FAIL (all) |
| L11 uniform gas, 5% | sBar undefined (divergent exchange-hole second moment); closure gives 59% mean error | not evaluable / FAIL |
| G2/97, base + LR2, MAE<6 after shifts<1.7 | N=1 53.6/3.70; cand1 58.2/7.36; cand2 21.8/5.68 | FAIL (all) |
| Reserve G2/97 | srPBE+GWS one-electron-free: 14.58/1.98 | FAIL |

See NOTES.md for definitions, files and the full table references.
