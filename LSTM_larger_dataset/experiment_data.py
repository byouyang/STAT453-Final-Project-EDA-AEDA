"""Read the five generated arms and split their common original sources."""

import csv
from collections import defaultdict
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parent / "LSTM-Test"
sys.path.insert(0, str(LEGACY))
from lstm_experiments.text_utils import punctuation_insensitive_key

DATA = ROOT.parent / "large_dataset"
FILES = {
    "original": "sst2_train_10000.txt",
    "repeated": "sst2_train_10000_repeated_6x.txt",
    "eda": "eda_sst2_train_10000.txt",
    "aeda": "aeda_sst2_train_10000.txt",
    "eda_aeda": "eda_aeda_sst2_train_10000.txt",
}
LABELS = dict(original="Original", repeated="Original ×6", eda="EDA",
              aeda="AEDA", eda_aeda="EDA → AEDA")
SIZES = ("half", "full")
SEEDS = (42, 43, 44, 45, 46)
SPLIT_SEED = 2026


def read_data():
    arms = {}
    for name, filename in FILES.items():
        records = []
        with (DATA / filename).open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                fields = line.rstrip("\n").split("\t")
                if len(fields) != 2 or fields[0] not in ("0", "1") or not fields[1].strip():
                    raise ValueError(f"{filename}, line {number}: expected a binary label and text")
                records.append({"label": int(fields[0]), "text": fields[1].strip()})
        expected = 10_000 if name == "original" else 60_000
        if len(records) != expected:
            raise ValueError(f"{filename}: expected {expected:,} rows, found {len(records):,}")
        arms[name] = records
    return arms


def is_punctuated(source, variant):
    words = iter(source.split())
    word = next(words, None)
    for token in variant.split():
        if token == word:
            word = next(words, None)
        elif token not in (".", ",", "!", "?", ";", ":"):
            return False
    return word is None


def split_sources(arms):
    originals = arms["original"]
    parent = list(range(len(originals)))

    def group(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Join source families if any training variant matches another original.
    # Thus the six-row blocks and normalized matches cannot cross a holdout.
    owners = {}
    for i, row in enumerate(originals):
        key = punctuation_insensitive_key(row["text"])
        parent[group(i)] = group(owners.setdefault(key, i))
    for i, original in enumerate(originals):
        cleaned = re.sub("[^a-z]+", " ", original["text"].lower().replace("'", "").replace("’", "")).strip()
        if arms["eda"][6 * i + 5]["text"] != cleaned:
            raise ValueError(f"EDA original is out of alignment at source {i + 1}")
        for j in range(6 * i, 6 * i + 6):
            eda = arms["eda"][j]
            aeda = arms["aeda"][j]
            sequential = arms["eda_aeda"][j]
            if (arms["repeated"][j] != original
                    or any(r["label"] != original["label"] for r in (eda, aeda, sequential))
                    or not is_punctuated(original["text"], aeda["text"])
                    or not is_punctuated(eda["text"], sequential["text"])):
                raise ValueError(f"Augmentation block is out of alignment at row {j + 1}")
            other = owners.get(punctuation_insensitive_key(eda["text"]))
            if other is not None:
                parent[group(i)] = group(other)

    groups = defaultdict(list)
    for i in range(len(originals)):
        groups[group(i)].append(i)
    # Two complementary halves of each split. Place larger groups first so that
    # singleton groups can fill the exact quotas at the end.
    rng = random.Random(SPLIT_SEED)
    families = list(groups.values())
    rng.shuffle(families)
    families.sort(key=len, reverse=True)
    remaining = [3750, 1000, 250] * 2
    bins = [[] for _ in remaining]
    for family in families:
        weights = [room if room >= len(family) else 0 for room in remaining]
        slot = rng.choices(range(6), weights=weights, k=1)[0]
        bins[slot].extend(family)
        remaining[slot] -= len(family)
    result = {"half": {}, "full": {}}
    for j, split in enumerate(("train", "validation", "test")):
        result["half"][split] = sorted(bins[j])
        result["full"][split] = sorted(bins[j] + bins[j + 3])
    return result


def fitting_rows(arms, condition, indices):
    width = 1 if condition == "original" else 6
    rows = arms[condition]
    return [rows[i * width + offset] for i in indices for offset in range(width)]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
