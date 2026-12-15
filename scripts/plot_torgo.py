"""Summarize paired TORGO results and render static figures."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

MODELS = {"openai": "OpenAI", "whisper": "Whisper Large V3", "qwen": "Qwen3-ASR 0.6B", "yandex": "SpeechKit"}
GROUPS = {"Dysarthria": ("F", "M"), "Control": ("FC", "MC")}
COLORS = ("#8b3e40", "#286777")


def wer(rows):
    return sum(int(row["edits"]) for row in rows) / sum(int(row["reference_words"]) for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--output", type=Path, default=Path("research/torgo"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.comparison.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    providers = [provider for provider in MODELS if any(row["provider"] == provider for row in rows)]
    success = Counter(row["file"] for row in rows if row["status"] == "ok")
    paired = [row for row in rows if success[row["file"]] == len(providers)]
    speakers = sorted({row["speaker"] for row in paired})
    summary = []
    fig, axis = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for group_index, (group, codes) in enumerate(GROUPS.items()):
        group_wer = []
        for provider in providers:
            attempts = [row for row in rows if row["group"] in codes and row["provider"] == provider]
            subset = [row for row in paired if row["group"] in codes and row["provider"] == provider]
            if not subset:
                raise ValueError(f"No paired responses for {group} / {provider}")
            group_wer.append(wer(subset))
            summary.append({
                "group": group, "provider": provider, "model": subset[0]["model"],
                "attempts": len(attempts), "api_errors": sum(row["status"] != "ok" for row in attempts),
                "paired_clips": len(subset), "speakers": len({row["speaker"] for row in subset}),
                "reference_words": sum(int(row["reference_words"]) for row in subset),
                "edits": sum(int(row["edits"]) for row in subset),
                "wer": round(wer(subset), 6), "exact": sum(row["exact"] == "True" for row in subset),
            })
        bars = axis.bar([index + (group_index - 0.5) * 0.34 for index in range(len(providers))],
                        group_wer, width=0.32, label=group, color=COLORS[group_index])
        axis.bar_label(bars, labels=[f"{value:.1%}" for value in group_wer], padding=3)
    axis.set_xticks(range(len(providers)), [MODELS[provider] for provider in providers])
    axis.set(title="TORGO: word error rate by group", ylabel="Word error rate",
             ylim=(0, max(1.05, max(row["wer"] for row in summary) * 1.15)))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    fig.savefig(args.output / "wer-by-group.png", dpi=180)
    plt.close(fig)

    matrix = [[wer([row for row in paired if row["speaker"] == speaker and row["provider"] == provider])
               for provider in providers] for speaker in speakers]
    fig, axis = plt.subplots(figsize=(8, max(3.5, len(speakers) * 0.56)), layout="constrained")
    chart = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, max(map(max, matrix))), aspect="auto")
    for i, speaker in enumerate(speakers):
        for j, value in enumerate(matrix[i]):
            axis.text(j, i, f"{value:.1%}", ha="center", va="center", color="white" if value > chart.norm.vmax * 0.58 else "#11243b")
    axis.set_xticks(range(len(providers)), [MODELS[provider] for provider in providers])
    labels = [f"{speaker} (n={sum(row['speaker'] == speaker for row in paired) // len(providers)})" for speaker in speakers]
    axis.set_yticks(range(len(speakers)), labels)
    axis.set(title="TORGO: word error rate by speaker", ylabel="Speaker and number of paired clips")
    fig.colorbar(chart, ax=axis, format=PercentFormatter(1), label="Word error rate")
    fig.savefig(args.output / "wer-by-speaker.png", dpi=180)
    plt.close(fig)
    with (args.output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
