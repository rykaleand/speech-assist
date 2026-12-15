"""Summarize paired base/tuned local Qwen results and plot TORGO WER."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from speech_assist.metrics import words


SOURCE = Path("results/qwen-torgo-sft")
DEST = Path("research/qwen-torgo-sft")


def read(name):
    with (SOURCE / name).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    latest = {row["id"]: row for row in rows}
    if any(row["error"] for row in latest.values()):
        raise ValueError(f"Inference errors in {name}")
    return latest


def write(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    groups = {}
    with Path("results/torgo-300/test.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[Path(row["file"]).stem] = ("Дизартрия" if row["group"] in ("F", "M")
                                                     else "Контроль")
    base, tuned = read("base-torgo.csv"), read("tuned-torgo.csv")
    if set(base) != set(tuned) or set(base) != set(groups):
        raise ValueError("TORGO results must contain the same 60 test recordings")
    detail, totals = [], defaultdict(lambda: [0, 0, 0, 0])
    for key in sorted(base):
        left, right = base[key], tuned[key]
        if left["reference"] != right["reference"]:
            raise ValueError(f"Reference mismatch: {key}")
        count = len(words(left["reference"]))
        group = groups[key]
        detail.append(dict(id=key, group=group, reference=left["reference"],
                           base_text=left["text"], tuned_text=right["text"],
                           base_wer=left["wer"], tuned_wer=right["wer"]))
        for label, row in (("Исходная", left), ("После обучения", right)):
            cell = totals[(group, label)]
            cell[0] += 1
            cell[1] += count
            cell[2] += round(float(row["wer"]) * count)
            cell[3] += words(left["reference"]) == words(row["text"])
    write(DEST / "torgo-paired.csv", detail[0].keys(), detail)
    summary = []
    for group in ("Дизартрия", "Контроль"):
        for label in ("Исходная", "После обучения"):
            clips, ref_words, edits, exact = totals[(group, label)]
            summary.append(dict(group=group, model=label, clips=clips,
                                reference_words=ref_words, edits=edits,
                                wer=round(edits / ref_words, 6), exact=exact))
    write(DEST / "summary.csv", summary[0].keys(), summary)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for offset, label, color in ((-0.18, "Исходная", "#5278ad"),
                                 (0.18, "После обучения", "#da8054")):
        values = [next(row["wer"] for row in summary if row["group"] == group
                       and row["model"] == label) * 100
                  for group in ("Дизартрия", "Контроль")]
        bars = ax.bar([i + offset for i in range(2)], values, width=0.36,
                      label=label, color=color)
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_xticks([0, 1], ["Дизартрия (30)", "Контроль (30)"])
    ax.set_ylabel("WER, %")
    ax.set_title("Qwen3-ASR-0.6B: TORGO, тестовые записи")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DEST / "wer-before-after.png", dpi=180)
    plt.close(fig)

    brother_base, brother_tuned = read("base-brother.csv"), read("tuned-brother.csv")
    if set(brother_base) != set(brother_tuned):
        raise ValueError("Brother results must contain the same recordings")
    with Path("data/training.csv").open(encoding="utf-8-sig", newline="") as stream:
        brother_references = {row["id"]: row for row in csv.DictReader(stream)}
    if set(brother_base) != set(brother_references):
        raise ValueError("Brother references changed")
    brother = []
    for key in sorted(brother_base):
        left, right = brother_base[key], brother_tuned[key]
        reference = brother_references[key]
        if left["reference"] != reference["text"] or right["reference"] != reference["text"]:
            raise ValueError(f"Brother reference changed for {key}")
        brother.append(dict(id=key, reference=reference["text"],
                            reference_verified=reference["verified"],
                            base_text=left["text"], tuned_text=right["text"],
                            base_wer=left["wer"], tuned_wer=right["wer"]))
    write(DEST / "brother-paired.csv", brother[0].keys(), brother)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
