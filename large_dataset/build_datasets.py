"""Build five headerless UTF-8 label<TAB>text files next to this script.

One-time setup:
    python -m pip install -r requirements.txt

Run:
    python build_datasets.py

Use the project's existing layout, with eda_nlp beside the project repository.
Each run replaces the five output files after both augmentation stages succeed.
"""

import os
from pathlib import Path
import random
from random import Random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

OUTPUT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = OUTPUT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))
from aeda_augment import aeda as insert_punctuation

EDA_CODE = PROJECT_DIR.parent / "eda_nlp" / "code"
SAMPLE_SIZE = 10_000
SAMPLE_SEED = 42
ROWS_PER_SOURCE = 6
PROGRESS_INTERVAL = 1_000


def original_rows():
    from datasets import load_dataset

    train = load_dataset("stanfordnlp/sst2", split="train")
    count = 0
    for row in train.shuffle(seed=SAMPLE_SEED):
        # EDA needs letters, and AEDA needs a gap between tokens.
        text = re.sub(r"[\t\r\n]+", " ", row["sentence"])
        if not re.search(r"[A-Za-z]", text) or len(text.split()) < 2:
            continue
        label = row["label"]
        if label not in (0, 1):
            raise ValueError(f"Unexpected SST-2 training label: {label}")
        yield f"{label}\t{text}\n"
        count += 1
        if count == SAMPLE_SIZE:
            return


def eda_rows(original):
    sys.path.insert(0, str(EDA_CODE))
    from eda import eda

    random.seed(1)  # Match the EDA CLI's initialization.
    with original.open(encoding="utf-8") as source:
        for line in source:
            label, text = line.rstrip("\n").split("\t", 1)
            for variant in eda(text, num_aug=ROWS_PER_SOURCE - 1):
                yield f"{label}\t{variant}\n"


def aeda_rows(input_path, copies):
    rng = Random(0)  # Same seed and punctuation ratio as the project AEDA CLI.
    with input_path.open(encoding="utf-8") as source:
        for line in source:
            label, text = line.rstrip("\n").split("\t", 1)
            seen = set()
            # Even a two-token input has six possibilities, one per punctuation mark.
            while len(seen) < copies:
                variant = insert_punctuation(text, 0.3, rng)
                if variant not in seen:
                    seen.add(variant)
                    yield f"{label}\t{variant}\n"


def repeated_rows(original):
    with original.open(encoding="utf-8") as source:
        for row in source:
            for _ in range(ROWS_PER_SOURCE):
                yield row


def write_rows(path, rows, total):
    def report(count):
        print(f"{path.name}  {count:,}/{total:,} rows", flush=True)

    report(0)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as target:
        for count, row in enumerate(rows, start=1):
            target.write(row)
            if count % PROGRESS_INTERVAL == 0 or count == total:
                report(count)
    if count != total:
        raise ValueError(f"{path.name} produced {count:,} rows, expected {total:,}")


def main():
    import nltk
    from nltk.corpus import wordnet

    if not (EDA_CODE / "eda.py").is_file():
        raise FileNotFoundError(f"Missing project augmentation script: {EDA_CODE / 'eda.py'}")
    try:
        wordnet.ensure_loaded()
    except LookupError:
        print("Downloading the WordNet corpus for EDA...", flush=True)
        nltk.download("wordnet", raise_on_error=True)
        wordnet.ensure_loaded()

    with TemporaryDirectory(dir=OUTPUT_DIR) as temporary:
        stage = Path(temporary)
        original = stage / "sst2_train_10000.txt"
        repeated = stage / "sst2_train_10000_repeated_6x.txt"
        eda = stage / "eda_sst2_train_10000.txt"
        aeda = stage / "aeda_sst2_train_10000.txt"
        sequential = stage / "eda_aeda_sst2_train_10000.txt"

        expanded_size = SAMPLE_SIZE * ROWS_PER_SOURCE
        write_rows(original, original_rows(), SAMPLE_SIZE)
        write_rows(repeated, repeated_rows(original), expanded_size)
        write_rows(eda, eda_rows(original), expanded_size)
        write_rows(sequential, aeda_rows(eda, copies=1), expanded_size)
        write_rows(aeda, aeda_rows(original, copies=ROWS_PER_SOURCE), expanded_size)

        for dataset in (original, repeated, eda, aeda, sequential):
            destination = OUTPUT_DIR / dataset.name
            dataset.replace(destination)
            print(f"Saved {destination}")


if __name__ == "__main__":
    # The EDA implementation iterates over sets; fix their order across runs.
    if os.environ.get("PYTHONHASHSEED") != "0":
        result = subprocess.run(
            [sys.executable, __file__], env=dict(os.environ, PYTHONHASHSEED="0")
        )
        sys.exit(result.returncode)
    main()
