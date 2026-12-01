# Larger SST-2 LSTM experiment

From this directory, run all 50 models with one command.

~~~powershell
python .\run_all.py
~~~

The runner reuses the active Python environment if it contains the training dependencies, then looks for the previous LSTM environment. It can create a local environment and install the original LSTM requirements. It reuses the saved 300-dimensional GloVe vectors when available. Its default device is CUDA when supported and CPU otherwise. Use the same device when resuming.

~~~powershell
python .\run_all.py --check-only
python .\run_all.py --device cpu
~~~

The first command checks row counts, labels, source alignment, and split construction without training. The second runs the grid on CPU. An existing vector file can be supplied with `--glove-path`.

## Experimental design

| Source pool | Training originals | Training rows in each sixfold arm | Validation originals | Test originals |
|---|---:|---:|---:|---:|
| Half | 3,750 | 22,500 | 1,000 | 250 |
| Full | 7,500 | 45,000 | 2,000 | 500 |

Each size compares the original, repeated original, EDA, AEDA, and EDA → AEDA on training seeds 42 through 46. Split seed 2026 fixes source membership across methods and training seeds. The half experiment uses a random nested half of each full partition. Each original and its six-row blocks remain together. Source families linked by punctuation-insensitive matches to another original share a partition. Holdouts contain the original text only. These are internal SST-2 holdouts, and the source file includes phrases without review-level identifiers.

Training imports the previous experiment’s tokenizer, frozen GloVe embeddings, two-layer bidirectional LSTM, optimizer, validation-loss early stopping, and best-checkpoint evaluation. Within a size, all methods share a vocabulary fitted on the union of training arms and the same initial model parameters for a given seed. The model uses batches of 64 and Adam with learning rate 0.001, for up to 30 epochs with patience 3.

## Outputs and resuming

The runner prints the size, method, seed, grid position, and epoch losses. Run the same command again after an interruption. Runs with a finished metrics record and checkpoint are skipped. An interrupted model restarts from its first epoch. Configuration and input hashes protect against mixing results from different runs.

The final report is `results/REPORT.md`. It includes mean test accuracy, sample standard deviation across seeds, paired differences from both original controls, and a full-versus-half comparison. `metrics.csv` records all 50 runs, `summary.csv` summarizes the ten conditions, and `accuracy.png` plots their mean accuracy and variability. The per-run JSON files include epoch histories. `source_splits.csv` identifies the one-based original file line used in each partition.
