# CNN results on SST-2

Test accuracy is averaged across five paired training seeds (42–46). SD is the sample standard deviation across seeds. Differences are in percentage points.

## Half dataset

| Method | Training rows | Validation / test originals | Test accuracy (mean ± SD) | Δ vs original | Δ vs repeated |
|---|---:|---:|---:|---:|---:|
| Original | 3,750 | 1,000 / 250 | 82.40% ± 1.10 | +0.00 | -0.40 |
| Original ×6 | 22,500 | 1,000 / 250 | 82.80% ± 1.23 | +0.40 | +0.00 |
| EDA | 22,500 | 1,000 / 250 | 82.96% ± 1.22 | +0.56 | +0.16 |
| AEDA | 22,500 | 1,000 / 250 | 82.24% ± 1.00 | -0.16 | -0.56 |
| EDA → AEDA | 22,500 | 1,000 / 250 | 83.60% ± 1.36 | +1.20 | +0.80 |

EDA → AEDA reached the highest mean accuracy among the augmentation methods (83.60%). Its paired difference from repeating the originals was +0.80 percentage points.

## Full dataset

| Method | Training rows | Validation / test originals | Test accuracy (mean ± SD) | Δ vs original | Δ vs repeated |
|---|---:|---:|---:|---:|---:|
| Original | 7,500 | 2,000 / 500 | 84.00% ± 0.81 | +0.00 | -0.04 |
| Original ×6 | 45,000 | 2,000 / 500 | 84.04% ± 1.19 | +0.04 | +0.00 |
| EDA | 45,000 | 2,000 / 500 | 83.32% ± 0.91 | -0.68 | -0.72 |
| AEDA | 45,000 | 2,000 / 500 | 83.76% ± 1.08 | -0.24 | -0.28 |
| EDA → AEDA | 45,000 | 2,000 / 500 | 83.24% ± 1.08 | -0.76 | -0.80 |

AEDA reached the highest mean accuracy among the augmentation methods (83.76%). Its paired difference from repeating the originals was -0.28 percentage points.

## Full versus half

| Method | Full minus half mean test accuracy (pp) |
|---|---:|
| Original | +1.60 |
| Original ×6 | +1.24 |
| EDA | +0.36 |
| AEDA | +1.52 |
| EDA → AEDA | -0.36 |

## Interpretation

The repeated-original control matches the number of fitting rows and optimizer steps per epoch in the augmented arms. All methods within a size share unaugmented validation and test sets. The half-size holdouts are subsets of the full-size holdouts, so size comparisons also reflect a change in the evaluated examples. These holdouts come from the SST-2 training file.

The five seeds measure training variability on one source partition. Related phrases from the same review may occur in different partitions because the source file has no review IDs.

![Test accuracy across seeds](accuracy.png)

![Training and validation loss by epoch for each seed](loss.png)
