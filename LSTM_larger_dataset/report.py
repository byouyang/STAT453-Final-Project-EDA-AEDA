"""Summarize the complete paired five-seed experiment."""

import json
from statistics import mean, stdev

from experiment_data import FILES, LABELS, ROOT, SEEDS, SIZES, write_csv


def make_report(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics, summary = [], []
    scores = {}
    histories = {}
    for size in SIZES:
        for arm in FILES:
            for seed in SEEDS:
                path = results / "runs" / f"{size}_{arm}_{seed}.json"
                if not path.is_file():
                    raise ValueError(f"Report needs the completed run {path.stem}")
                run = json.loads(path.read_text(encoding="utf-8"))
                metrics.append({k: v for k, v in run.items() if k != "history"})
                scores[size, arm, seed] = run["test_accuracy"] * 100
                histories[size, arm, seed] = run["history"]
    write_csv(results / "metrics.csv", metrics)
    lines = [
        "# LSTM results on SST-2", "",
        "Test accuracy is averaged across five paired training seeds (42–46). "
        "SD is the sample standard deviation across seeds. Differences are in percentage points.", "",
    ]
    for size in SIZES:
        lines += [f"## {size.capitalize()} dataset", "",
                  "| Method | Training rows | Validation / test originals | Test accuracy (mean ± SD) | Δ vs original | Δ vs repeated |",
                  "|---|---:|---:|---:|---:|---:|"]
        for arm in FILES:
            runs = [r for r in metrics if r["size"] == size and r["condition"] == arm]
            acc = [scores[size, arm, seed] for seed in SEEDS]
            row = dict(size=size, condition=arm, seeds=len(acc), train_rows=runs[0]["train_samples"],
                       mean_accuracy_pct=mean(acc), sd_accuracy_pp=stdev(acc),
                       mean_test_loss=mean(r["test_loss"] for r in runs))
            for control in ("original", "repeated"):
                deltas = [scores[size, arm, s] - scores[size, control, s] for s in SEEDS]
                row[f"delta_vs_{control}_pp"] = mean(deltas)
                row[f"sd_delta_vs_{control}_pp"] = stdev(deltas)
            summary.append(row)
            lines.append(f"| {LABELS[arm]} | {row['train_rows']:,} | {runs[0]['validation_samples']:,} / "
                         f"{runs[0]['test_samples']:,} | {mean(acc):.2f}% ± {stdev(acc):.2f} | "
                         f"{row['delta_vs_original_pp']:+.2f} | {row['delta_vs_repeated_pp']:+.2f} |")
        candidates = [r for r in summary if r["size"] == size and r["condition"] in ("eda", "aeda", "eda_aeda")]
        best = max(r["mean_accuracy_pct"] for r in candidates)
        for r in candidates:
            if r["mean_accuracy_pct"] == best:
                lines += ["", f"{LABELS[r['condition']]} reached the highest mean accuracy among the augmentation "
                          f"methods ({best:.2f}%). Its paired difference from repeating the originals was "
                          f"{r['delta_vs_repeated_pp']:+.2f} percentage points."]
        lines.append("")
    lines += ["## Full versus half", "",
              "| Method | Full minus half mean test accuracy (pp) |", "|---|---:|"]
    for arm in FILES:
        difference = mean(scores["full", arm, seed] - scores["half", arm, seed] for seed in SEEDS)
        lines.append(f"| {LABELS[arm]} | {difference:+.2f} |")
    lines += ["", "## Interpretation", "",
              "The repeated-original control matches the number of fitting rows and optimizer steps per epoch "
              "in the augmented arms. All methods within a size share unaugmented validation and test sets. "
              "The half-size holdouts are subsets of the full-size holdouts, so size comparisons also reflect "
              "a change in the evaluated examples. These holdouts come from the SST-2 training file.",
              "", "The five seeds measure training variability on one source partition. Related phrases from "
              "the same review may occur in different partitions because the source file has no review IDs.",
              "", "![Test accuracy across seeds](accuracy.png)",
              "", "![Training and validation loss by epoch for each seed](loss.png)", ""]
    write_csv(results / "summary.csv", summary)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for size, offset in zip(SIZES, (-0.09, 0.09)):
        rows = [r for r in summary if r["size"] == size]
        ax.errorbar([i + offset for i in range(len(rows))], [r["mean_accuracy_pct"] for r in rows],
                    yerr=[r["sd_accuracy_pp"] for r in rows], fmt="o", capsize=4, label=size.capitalize())
    ax.set_xticks(range(len(FILES)), list(LABELS.values()))
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Mean test accuracy and standard deviation across five seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results / "accuracy.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6), sharex=True, sharey=True)
    for i, size in enumerate(SIZES):
        for j, arm in enumerate(FILES):
            ax = axes[i, j]
            for seed in SEEDS:
                history = histories[size, arm, seed]
                epochs = [point["epoch"] for point in history]
                for metric, color in (("train_loss", "#3268a8"), ("validation_loss", "#aa5229")):
                    ax.plot(epochs, [p[metric] for p in history], color=color, alpha=.55,
                            label=metric.replace("_", " ") if seed == SEEDS[0] else None)
            ax.set_title(f"{size.capitalize()} · {LABELS[arm]}")
            if j == 0:
                ax.set_ylabel("Cross-entropy loss")
            if i == 1:
                ax.set_xlabel("Epoch")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(results / "loss.png", dpi=160)
    plt.close(fig)
    report = results / "REPORT.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved to {report}", flush=True)


if __name__ == "__main__":
    make_report(ROOT / "results")
