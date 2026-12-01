# LSTM results on SST-2

Test accuracy is averaged across five paired training seeds (42–46). SD is the sample standard deviation across seeds. Differences are in percentage points.

## Half dataset

| Method | Training rows | Validation / test originals | Test accuracy (mean ± SD) | Δ vs original | Δ vs repeated |
|---|---:|---:|---:|---:|---:|
| Original | 3,750 | 1,000 / 250 | 85.28% ± 1.78 | +0.00 | +0.24 |
| Original ×6 | 22,500 | 1,000 / 250 | 85.04% ± 2.60 | -0.24 | +0.00 |
| EDA | 22,500 | 1,000 / 250 | 85.52% ± 1.34 | +0.24 | +0.48 |
| AEDA | 22,500 | 1,000 / 250 | 83.76% ± 0.46 | -1.52 | -1.28 |
| EDA → AEDA | 22,500 | 1,000 / 250 | 84.16% ± 2.13 | -1.12 | -0.88 |

EDA reached the highest mean accuracy among the augmentation methods (85.52%). Its paired difference from repeating the originals was +0.48 percentage points.

## Full dataset

| Method | Training rows | Validation / test originals | Test accuracy (mean ± SD) | Δ vs original | Δ vs repeated |
|---|---:|---:|---:|---:|---:|
| Original | 7,500 | 2,000 / 500 | 84.48% ± 0.52 | +0.00 | +0.80 |
| Original ×6 | 45,000 | 2,000 / 500 | 83.68% ± 1.11 | -0.80 | +0.00 |
| EDA | 45,000 | 2,000 / 500 | 84.32% ± 0.95 | -0.16 | +0.64 |
| AEDA | 45,000 | 2,000 / 500 | 83.24% ± 0.46 | -1.24 | -0.44 |
| EDA → AEDA | 45,000 | 2,000 / 500 | 84.88% ± 0.82 | +0.40 | +1.20 |

EDA → AEDA reached the highest mean accuracy among the augmentation methods (84.88%). Its paired difference from repeating the originals was +1.20 percentage points.

## Full versus half

| Method | Full minus half mean test accuracy (pp) |
|---|---:|
| Original | -0.80 |
| Original ×6 | -1.36 |
| EDA | -1.20 |
| AEDA | -0.52 |
| EDA → AEDA | +0.72 |

## Interpretation

The repeated-original control matches the number of fitting rows and optimizer steps per epoch in the augmented arms. All methods within a size share unaugmented validation and test sets. The half-size holdouts are subsets of the full-size holdouts, so size comparisons also reflect a change in the evaluated examples. These holdouts come from the SST-2 training file.

The five seeds measure training variability on one source partition. Related phrases from the same review may occur in different partitions because the source file has no review IDs.

![Test accuracy across seeds](accuracy.png)

![Training and validation loss by epoch for each seed](loss.png)
