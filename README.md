# Learner-level conformal risk control for assistance decisions (4865-SOIC)

Code and result files for the revised manuscript
"Learner-Level Conformal Risk Control with Delayed Labels for Assistance Decisions in Adaptive Learning"
(M. Khoual, Z. Elkaimbillah, A. Ettalbi; Statistics, Optimization and Information Computing, revision 2026).

## Data (not redistributed)
- MOOC-Radar: `student-problem-fine.json`, `problem.json` from https://github.com/THU-KEG/MOOC-Radar
- ASSISTments 2009 (updated): `assist2009_updated_train.csv`, `assist2009_updated_test.csv` from https://github.com/jennyzhang0215/DKVMN
- ReCal-GR cohort code (`recal/cohort.py`), placed in a folder `recal_gr/` next to `code/`.

## Install
    pip install -r requirements.txt

## Run (in order, from `code/`)
1. `build.py`, `items.py`, `features.py`, `scores.py`: MOOC-Radar cohorts (k = 2, 3, 5), features, out-of-fold scores.
2. `a09.py`: ASSISTments cohort and scores.
3. `eval_main.py`, `table4like.py`: Table 4 reproduction (Appendix A) and ASSISTments rows.
4. `batch_rev.py`, `batch_rev_any.py`: Tables 6, 8, 9 and the trade-off grid.
5. `online_rev.py`, `online_rev2.py`: Tables 10 and 11, projection, drift windows, pending labels.
6. `seeds.py`: ten draws of the common splits (Appendix A).
7. `fig8.py`: Figure 7.

Library: `lcrc.py` (thresholds, rule, metrics), `common_splits.py` (100 common splits, seed 2026), `online.py`, `online2.py` (online layer).
Put the data in `data/` (`data/MOOCRadar/` and the two ASSISTments files) next to `code/`.
`results/` contains every result file cited in the revision.

## License
MIT
