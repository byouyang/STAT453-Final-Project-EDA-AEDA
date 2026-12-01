"""Launch all 50 runs, resume completed models, and write the final report."""

import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

from experiment_data import LEGACY, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Check all five files and both splits without training.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--glove-path", type=Path, help="Use an existing GloVe 6B 300d text file.")
    args = parser.parse_args()
    if args.check_only:
        from experiment_data import read_data, split_sources
        for size, splits in split_sources(read_data()).items():
            print(size, {name: len(ids) for name, ids in splits.items()})
        return

    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    python = Path(sys.executable)
    suffix = Path("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not all(importlib.util.find_spec(dep) for dep in ("torch", "numpy", "matplotlib")):
        python = next((p for p in (LEGACY / ".venv" / suffix, ROOT / ".venv" / suffix) if p.is_file()),
                      ROOT / ".venv" / suffix)
        if not python.is_file():
            subprocess.run([sys.executable, "-m", "venv", ROOT / ".venv"], check=True)
        if subprocess.run([python, "-c", "import torch, numpy, matplotlib"], env=env).returncode:
            subprocess.run([python, "-m", "pip", "install", "-r",
                            LEGACY / "lstm_experiments" / "requirements.txt"], env=env, check=True)
    cmd = [python, ROOT / "train_grid.py", "--device", args.device]
    if args.glove_path:
        cmd += ["--glove-path", args.glove_path.resolve()]
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
