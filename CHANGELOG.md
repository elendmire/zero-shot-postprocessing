# Changelog

## v2.0.1

Reproducibility fixes.

- The names `predictions_main` and `chronos2_predictions` stood for the 40-step (10-day) runs in
  `context_length_summary.py` and `short_context_summary.py`, and for the 160-step (40-day) runs in all other
  scripts, and the default context length was 40. Runs are now named by their context length
  (`timesfm_context_<N>`, `chronos2_context_<N>`) and the default is the main configuration of the paper, 160 steps.
- New `scripts/build_main_predictions.py`: the step that restricts the raw ensemble and the 160-step TimesFM-3 run
  to the common test set was missing. It replaces `refit_emos.py`; the prediction file no longer holds EMOS rows,
  which no script read.
- New `scripts/significance_tests.py` and `results/significance_tests`: the Diebold–Mariano tests quoted in the text.
- `run_lead_matched.py --oracle-covariate`: the control run with the observation as covariate.
- DRN scores in `error_metrics` are the mean over three seeds, as stated in the paper (previously one seed).
- `seasonal_breakpoints`: the first significant training size follows from the HAC Diebold–Mariano test, as in the
  paper's tables (previously from a day-blocked t-test).
- `gap_control_summary.py` reads `results/` by default.
- The checkpoints of TimesFM-3 and Chronos-2 are given with their Hugging Face commits.
- Every result file has a JSON sidecar, which now also records the package versions.
- All result files were recomputed with this version. The values equal those of v2.0.0 except the DRN rows of
  `error_metrics` and three entries of `seasonal_breakpoints` (both described above); fit times differ.
- `make_tables.py` writes the test results quoted in the text, states what the gap control and the oracle covariate
  show in numbers, and gives the median altitude of all 51 stations.
- Corrected the DOI of the EUPPBench station data (10.5281/zenodo.7708362).

## v2.0.0

Analysis code of the revised manuscript.
