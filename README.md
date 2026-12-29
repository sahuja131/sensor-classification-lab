# Sensor Classification Lab

An independent AI-assisted portfolio extension demonstrating group-separated time-series
classification and evaluation using simulated device operating states. All signal samples,
device identifiers and labels are generated locally. This is not a reproduction of a
university assignment, does not contain its source or weights, and is not an industrial
model or a claim of real-world classification accuracy.

## Problem

Infer one of four operating states (idle, steady, oscillating, surging) from a short,
three-channel signal window. Each fictional device has a different gain, offset and
ambient level; every window adds noise and random missing samples. A device may produce
all four states. Splitting random rows would allow a device's calibration characteristics
to appear in both training and test. This lab instead holds out complete devices.

## Run locally

Python 3.12, NumPy and scikit-learn. Tested on Python 3.12.16, NumPy 2.3.5,
scikit-learn 1.8.0. An environment with the dependencies already installed can run this
without a network connection. Otherwise install the requirements first:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m sensor_lab --output example_report.json
```

Optional `--seed`, `--split-seed`, `--devices`, `--windows-per-class`, and
`--missing-rate` flags configure the synthetic experiment. The report records these
parameters and exact device group IDs; rerunning the same configuration on the tested
environment is deterministic.

## Modeling and evaluation

1. Generate four equally represented states per device, with random gain/offset,
   stochastic noise, oscillation phase/frequency and missingness.
2. Randomize **device IDs**, rather than individual windows, into approximately
   60% train, 20% validation and 20% test partitions.
3. Extract per-window features. A mean-only model receives observed means and
   missingness. A richer model receives dispersion, quantile range, temporal
   differences, spectral measures, slope and missingness. Interpolation is
   performed only within the same window. No group ID is passed to a model.
4. Compare majority-class, logistic regression and a temporal-feature random forest.
   Each pipeline fits median imputation and scaling, where applicable, only on
   training windows. An all-missing channel remains a missing value for imputation.
5. Select the candidate by **validation macro F1** and evaluate that trained
   candidate on the held-out test partition without fitting on validation or test.
   The held-out report includes accuracy, balanced accuracy, macro F1 and a
   confusion matrix.

## Measured example

Default run: 32 synthetic devices, 14 windows per state per device, 128 samples
per channel, 4% sample missingness. Split: 19 train devices (1,064 windows),
6 validation devices (336 windows), 7 test devices (392 windows).

| Candidate | Validation accuracy | Validation macro F1 |
| --- | ---: | ---: |
| Majority class | 25.00% | 10.00% |
| Mean logistic | 38.99% | 34.61% |
| Temporal forest | 87.50% | 86.83% |

Temporal forest selected by validation macro F1. The fixed held-out test recorded
**84.44% accuracy**, **84.44% balanced accuracy**, and **84.05% macro F1**.
The attached JSON report includes the actual results. The confusion matrix shows
particularly overlapping idle and steady classes (46 of 98 steady windows predicted idle).

## Verification

Nine tests verify deterministic dataset and group splits, exhaustive/disjoint
partitions, missing-channel feature handling, training-only preprocessing,
validation selection, test confusion accounting, end-to-end deterministic results,
CLI operation and bad-input handling.

## Limitations

- The signal generator deliberately embeds state patterns. The metrics only establish
  behavior on this synthetic scenario; no device, human activity, or production data
  has been evaluated.
- A single deterministic split is not a confidence interval or a deployment estimate.
  A rigorous next experiment would use repeated independently chosen device partitions,
  record variability, and reserve an untouched final dataset until all design decisions.
- Models predict entire windows offline; streaming latency, compute cost,
  missingness mechanisms, device drift, and unknown-state rejection are not validated.
- Feature interpolation is appropriate for complete-window classification, not a
  streaming detector. Missing values are simulated at random, so real sensor faults
  may behave differently.
