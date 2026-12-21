# Bayesian prior and RR-interval shift correction, MIT-BIH to INCART

Train on MIT-BIH (DS1), test in-domain (DS2) and externally (INCART). Question: do label-free
class-prior re-estimation and per-record RR normalisation improve SVEB classification?

## Run order (Python 3.11)

```
pip install -r requirements.txt
python download_data.py     # only if data/ is empty (PhysioNet, about 1 GB)
python check_data.py        # builds the beat caches, audits them -> results/data_summary.md
python tune_features.py     # DS1 only -> results/feature_selection.csv (winner is in src/config.py)
python run_real.py          # main study -> results/main_results.{json,md}, posteriors.npz
python run_analysis.py      # supplementary -> results/analysis.{json,md}, incart_per_record.csv
python make_figures.py      # -> results/figures/, results/main_results.csv
python -m pytest -q tests
python run_synthetic.py     # code check on synthetic data, not evidence about real ECGs
```

## Design

- **Data:** lead MLII (MIT-BIH) / II (INCART), 0.5-40 Hz band-pass, resampled to 360 Hz, beat window
  0.3 s before to 0.4 s after the annotated R peak. AAMI classes N, SVEB, VEB. F and Q beats are
  left out of training and scoring but still count for RR intervals.
- **Features:** chosen on DS1 by leave-one-patient-out among 64 candidates (`config.CANDIDATES`):
  8 PCA components, log RR (pre, post, local), RR ratios, QRS shape, and context from past beats.
- **Models:** shared-covariance Gaussian discriminant (primary; shrinkage chosen on DS1) and one MLP
  (64 units; headline averages 3 seeds, 5 seeds reported separately). Both use the same features.
- **Corrections:** Saerens EM prior re-estimation over the whole unlabeled target; RR normalisation
  (absolute RR divided by the record's median); Bayes-risk decision with cost 5 for an ectopic beat
  called normal and 1 for other errors.
- **Uncertainty:** 2000 bootstrap resamples of whole records (also by patient), with paired intervals
  for the change from the uncorrected model.

## Evaluation rules

- `experiments.predict` receives target data with the labels removed; labels are used in
  `experiments.evaluate`. `tests/test_protocol.py` checks this.
- Target labels choose nothing. Parts of `run_analysis.py` use them for diagnosis and say so.
- The feature rule uses DS1 only and was run once.
- RR median and EM use the whole target data, so the corrections are offline.
- Records 201 (DS1) and 202 (DS2) are the same person; results without 202 are in `analysis.md`.
- The uncorrected features never use the record median. Ratio and context features are unchanged by
  RR rescaling, so "RR normalisation" changes only the three absolute RR features.

## Layout

`src/` code, `tests/` pytest checks. `results/` is created when the scripts run (tables, figures,
`posteriors.npz`).
