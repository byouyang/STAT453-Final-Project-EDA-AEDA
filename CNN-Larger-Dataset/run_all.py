"""Run the larger SST-2 CNN experiment."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
LSTM_GRID = ROOT.parent / "LSTM_larger_dataset"
sys.path.insert(0, str(LSTM_GRID))
from experiment_data import (DATA, FILES, LEGACY, SEEDS, SIZES, SPLIT_SEED,
                             fitting_rows, read_data, split_sources, write_csv)
from lstm_experiments import config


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
    for directory in (folder, LSTM_GRID / "data" / "embeddings"):
        candidate = directory / shared.name
        if candidate.is_file():
            return candidate
    subprocess.run([sys.executable, LEGACY / "lstm_experiments" / "download_glove.py",
                    "--output-dir", folder], check=True)
    return folder / shared.name


def validated_data():
    arms = read_data()
    splits = split_sources(arms)
    manifest = [
        dict(size=size, split=split, source_line=str(i + 1),
             label=str(arms["original"][i]["label"]))
        for size, parts in splits.items() for split, ids in parts.items() for i in ids
    ]
    with (LSTM_GRID / "results" / "source_splits.csv").open(encoding="utf-8", newline="") as stream:
        archived = list(csv.DictReader(stream))
    if manifest != archived:
        raise ValueError("The computed splits differ from the archived LSTM source splits.")

    # Git on Windows can check out text with CRLF. Compare normalized bytes
    # against the original experiment's LF input hashes.
    data_hashes = {
        filename: hashlib.sha256((DATA / filename).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for filename in FILES.values()
    }
    reference = json.loads((LSTM_GRID / "results" / "configuration.json").read_text(encoding="utf-8"))
    if data_hashes != reference["files_sha256"]:
        raise ValueError("A large_dataset input differs from the archived LSTM experiment.")
    return arms, splits, manifest, data_hashes


def train_grid(device, glove, results, data):
    import torch
    from cnn_report import make_report
    from model import TextCNN
    from lstm_experiments.dataset import TextClassificationDataset
    from lstm_experiments.embeddings import build_vocabulary, load_glove_embeddings, save_vocabulary
    from lstm_experiments.train import set_global_seed, train_one_condition

    arms, splits, manifest_rows, data_hashes = data
    runs = results / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    training_files = ["train.py", "evaluate.py", "config.py",
                      "dataset.py", "embeddings.py", "text_utils.py"]
    code = [Path(__file__), ROOT / "model.py", LSTM_GRID / "experiment_data.py"]
    code += [LEGACY / "lstm_experiments" / name for name in training_files]
    configuration = {
        "model": "TextCNN", "files_sha256": data_hashes,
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
    write_csv(results / "source_splits.csv", manifest_rows)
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
                model = TextCNN(matrix)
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


def smoke_test(device, glove, data):
    from model import TextCNN
    from lstm_experiments.dataset import TextClassificationDataset
    from lstm_experiments.embeddings import build_vocabulary, load_glove_embeddings
    from lstm_experiments.train import set_global_seed, train_one_condition

    arms, splits, _, _ = data
    ids = splits["half"]
    train = fitting_rows(arms, "aeda", ids["train"][:32])
    vocab = build_vocabulary(train)
    embeddings = load_glove_embeddings(glove, vocab)
    marks = set(config.PUNCTUATION) & vocab.keys()
    if not marks or not marks <= embeddings.covered_tokens:
        raise ValueError("The AEDA sample's punctuation is missing from the GloVe vectors.")

    def encode(rows):
        return TextClassificationDataset(rows, vocab, config.MAX_SEQUENCE_LENGTH)

    validation = encode(fitting_rows(arms, "original", ids["validation"][:32]))
    test = encode(fitting_rows(arms, "original", ids["test"][:32]))
    seed = SEEDS[0]
    set_global_seed(seed)
    with TemporaryDirectory() as scratch:
        train_one_condition(
            TextCNN(embeddings.matrix), encode(train), validation, test,
            Path(scratch) / "smoke.pt", learning_rate=config.LEARNING_RATE,
            batch_size=config.BATCH_SIZE, max_epochs=1, patience=config.PATIENCE,
            seed=seed, device=device, checkpoint_metadata={"smoke_test": True},
        )
    print("Smoke test passed: tokenization, GloVe, training, checkpoint reload, and evaluation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Verify the five inputs and exact LSTM splits.")
    mode.add_argument("--smoke-test", action="store_true", help="Train for one epoch on a small subset for verification.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--glove-path", type=Path, help="Reuse an existing GloVe 6B 300d vector file.")
    args = parser.parse_args()

    data = validated_data()
    for size, parts in data[1].items():
        print(size, {name: len(ids) for name, ids in parts.items()}, flush=True)
    print(f"Verified LSTM input files and split membership. Planned runs: {len(SIZES) * len(FILES) * len(SEEDS)}.")
    if args.check_only:
        return

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from filelock import FileLock, Timeout

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable in this Python environment.")
    device = torch.device(device)
    if args.smoke_test:
        smoke_test(device, glove_file(args.glove_path), data)
        return

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    try:
        with FileLock(results / ".training.lock", timeout=0):
            train_grid(device, glove_file(args.glove_path), results, data)
    except Timeout:
        parser.exit(1, "Another runner is already writing this experiment's results.\n")


if __name__ == "__main__":
    main()
