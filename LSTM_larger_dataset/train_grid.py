"""Fit the two-size, five-condition, five-seed grid with the archived LSTM."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from experiment_data import (DATA, FILES, LEGACY, ROOT, SEEDS, SIZES, SPLIT_SEED,
                             fitting_rows, read_data, split_sources, write_csv)
from report import make_report
import torch
from filelock import FileLock, Timeout
from lstm_experiments import config
from lstm_experiments.dataset import TextClassificationDataset
from lstm_experiments.embeddings import build_vocabulary, load_glove_embeddings, save_vocabulary
from lstm_experiments.model import TextLSTM
from lstm_experiments.train import set_global_seed, train_one_condition


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def glove_file(requested):
    if requested is not None:
        if not requested.is_file():
            raise FileNotFoundError(requested)
        return requested
    shared = config.default_glove_path()
    if shared.is_file():
        return shared
    folder = ROOT / "data" / "embeddings"
    subprocess.run([sys.executable, LEGACY / "lstm_experiments" / "download_glove.py",
                    "--output-dir", folder], check=True)
    return folder / shared.name


def train_grid(device, glove, results):
    arms = read_data()
    splits = split_sources(arms)
    runs = results / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    training_files = ["model.py", "train.py", "evaluate.py", "config.py",
                      "dataset.py", "embeddings.py", "text_utils.py"]
    code = [Path(__file__), ROOT / "experiment_data.py"]
    code += [LEGACY / "lstm_experiments" / name for name in training_files]
    configuration = {
        "files_sha256": {f: digest(DATA / f) for f in FILES.values()},
        "code_sha256": {p.name: digest(p) for p in code},
        "glove_sha256": digest(glove), "torch": str(torch.__version__), "device": str(device),
        "training_seeds": list(SEEDS), "split_seed": SPLIT_SEED,
        "optimizer": "Adam", "learning_rate": config.LEARNING_RATE, "batch_size": config.BATCH_SIZE,
        "max_epochs": config.MAX_EPOCHS, "patience": config.PATIENCE,
        "max_sequence_length": config.MAX_SEQUENCE_LENGTH,
    }
    manifest = results / "configuration.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != configuration:
        raise ValueError("Inputs or training settings changed. Move the existing results folder before starting a new grid.")
    save_json(manifest, configuration)
    write_csv(results / "source_splits.csv", [
        dict(size=size, split=split, source_line=i + 1, label=arms["original"][i]["label"])
        for size, parts in splits.items() for split, ids in parts.items() for i in ids])
    total = len(SIZES) * len(FILES) * len(SEEDS)
    number = 0
    for size in SIZES:
        ids = splits[size]
        train = {name: fitting_rows(arms, name, ids["train"]) for name in FILES}
        vocab = build_vocabulary(row for rows in train.values() for row in rows)
        save_vocabulary(vocab, results / f"vocabulary_{size}.json")
        missing = {f"{size}_{name}_{seed}" for name in FILES for seed in SEEDS
                   if not complete(runs, size, name, seed)}
        if not missing:
            number += len(FILES) * len(SEEDS)
            continue
        print(f"{size}: loading GloVe for {len(vocab):,} training vocabulary entries", flush=True)
        matrix = load_glove_embeddings(glove, vocab).matrix
        def encode(rows):
            return TextClassificationDataset(rows, vocab, config.MAX_SEQUENCE_LENGTH)
        validation = encode(fitting_rows(arms, "original", ids["validation"]))
        test = encode(fitting_rows(arms, "original", ids["test"]))
        for condition in FILES:
            training = encode(train[condition])
            for seed in SEEDS:
                number += 1
                key = f"{size}_{condition}_{seed}"
                if key not in missing:
                    print(f"[{number}/{total}] {key} already complete")
                    continue
                print(f"[{number}/{total}] {key} on {device}, {len(training):,} training rows", flush=True)
                set_global_seed(seed)
                model = TextLSTM(matrix)
                checkpoint = runs / f"{key}.pt"
                metadata = dict(size=size, condition=condition, seed=seed, train_samples=len(training),
                                validation_samples=len(validation), test_samples=len(test))
                outcome = train_one_condition(
                    model, training, validation, test, checkpoint,
                    learning_rate=config.LEARNING_RATE, batch_size=config.BATCH_SIZE,
                    max_epochs=config.MAX_EPOCHS, patience=config.PATIENCE, seed=seed, device=device,
                    checkpoint_metadata=metadata)
                save_json(runs / f"{key}.json", {**metadata, **outcome})
                print(f"[{number}/{total}] {key} test accuracy {outcome['test_accuracy']:.2%}", flush=True)
    make_report(results)


def complete(runs, size, name, seed):
    key = f"{size}_{name}_{seed}"
    return (runs / f"{key}.json").is_file() and (runs / f"{key}.pt").is_file()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), required=True)
    parser.add_argument("--glove-path", type=Path)
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable in this Python environment.")
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    try:
        with FileLock(results / ".training.lock", timeout=0):
            train_grid(torch.device(device), glove_file(args.glove_path), results)
    except Timeout:
        parser.exit(1, "Another runner is already writing this experiment's results.\n")
