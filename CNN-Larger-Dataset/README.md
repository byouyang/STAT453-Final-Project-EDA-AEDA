# Larger SST-2 CNN experiment

This experiment compares training augmentation methods using a CNN and the same
SST-2 inputs, source partitions and training seeds as the larger LSTM experiment.

## Data and experimental design

All SST-2 examples come from the five prepared text files in `../large_dataset`.
The runner verifies the normalized input hashes and reproduces the archived LSTM
split exactly. Split seed 2026 fixes source membership across methods. Each half
partition is a subset of the corresponding full partition.

| Source pool | Training originals | Training rows in each sixfold arm | Validation originals | Test originals |
|---|---:|---:|---:|---:|
| Half | 3,750 | 22,500 | 1,000 | 250 |
| Full | 7,500 | 45,000 | 2,000 | 500 |

Each size runs Original, Original ×6, EDA, AEDA and EDA → AEDA with seeds 42–46.
This gives 50 independent training runs. Every arm within a size uses the same
unaugmented validation and test sets. Only training sources contribute augmented
or repeated rows. Vocabulary is fitted on the union of the training arms for
that size, with punctuation retained by the shared tokenizer.

The CNN uses frozen GloVe 6B 300d vectors, a width-5 convolution with 128 filters,
ReLU, global max pooling and a 20-unit hidden layer. It emits two logits.
The runner uses Adam (0.001), cross-entropy, batches of 64 and input sequences of
50 tokens, with up to 30 epochs and validation-loss patience of 3. Test results
come from the checkpoint with the lowest validation loss.

## Run from this directory

```powershell
python -m pip install -r requirements.txt
python .\run_all.py --check-only
python .\run_all.py --smoke-test --glove-path 'C:\path\to\glove.6B.300d.txt'
python .\run_all.py --glove-path 'C:\path\to\glove.6B.300d.txt'
```

Without `--glove-path`, the runner looks for existing GloVe vectors in the
repository and can download them to this experiment's `data/embeddings` directory.
GloVe is used for pretrained word vectors. All labeled examples use the prepared
SST-2 files described above.

The default device is CUDA when available in PyTorch and CPU otherwise. Use the
same device and inputs when resuming. A completed run has both a JSON record and
checkpoint and is skipped on restart. A run interrupted before completion
restarts from its first epoch. Keep the checkpoint and JSON together.

## Outputs

`results/REPORT.md` summarizes mean test accuracy and sample standard deviation
across seeds, paired differences from both original controls, and the full-minus-half
comparison. `metrics.csv` records each run, `summary.csv` records the ten
conditions, and `accuracy.png` and `loss.png` show accuracy and loss. The
`source_splits.csv` file identifies the original line numbers. Per-run JSON and
checkpoints are saved under `results/runs`. The smoke test uses a temporary
checkpoint and leaves the experiment results untouched.
