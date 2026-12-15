"""Summarize paired Qwen HDS and Yegor results with WER and CER."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from speech_assist.metrics import words


SOURCE = Path("results/hds")
DEST = Path("research/hds")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len({row["id"] for row in rows}) or any(row["error"] for row in rows):
        raise ValueError(f"Incomplete or repeated results: {path}")
    return {row["id"]: row for row in rows}


def distance(expected, actual):
    previous = list(range(len(actual) + 1))
    for i, wanted in enumerate(expected, 1):
        current = [i]
        for j, received in enumerate(actual, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (wanted != received)))
        previous = current
    return previous[-1]


def score(reference, hypothesis):
    ref_words, hyp_words = words(reference), words(hypothesis)
    ref_chars, hyp_chars = list("".join(ref_words)), list("".join(hyp_words))
    return len(ref_words), distance(ref_words, hyp_words), len(ref_chars), distance(ref_chars, hyp_chars)


def write(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with (SOURCE / "processed/manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = {row["id"]: row for row in csv.DictReader(stream) if row["split"] == "test"}
    if len(manifest) != 800:
        raise ValueError("Expected 800 HDS test clips")
    with Path("data/training.csv").open(encoding="utf-8-sig", newline="") as stream:
        yegor = {row["id"]: row for row in csv.DictReader(stream)}
    if len(yegor) != 13 or any(row["verified"].lower() != "true" for row in yegor.values()):
        raise ValueError("Expected 13 verified Yegor references")
    totals = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    for dataset, references, base_name, tuned_name, output_name in (
        ("hds", manifest, "base-hds.csv", "tuned-hds.csv", "hds-paired.csv"),
        ("yegor", yegor, "base-yegor.csv", "tuned-yegor.csv", "yegor-paired.csv"),
    ):
        base, tuned = read(SOURCE / base_name), read(SOURCE / tuned_name)
        if set(base) != set(references) or set(tuned) != set(references):
            raise ValueError(f"Mismatched paired results for {dataset}")
        paired = []
        for key in sorted(references):
            reference = references[key]["reference" if dataset == "hds" else "text"]
            if base[key]["reference"] != reference or tuned[key]["reference"] != reference:
                raise ValueError(f"Changed reference: {key}")
            group = (references[key]["group"] if dataset == "hds" else "yegor")
            values = {}
            for label, row in (("base", base[key]), ("tuned", tuned[key])):
                word_count, word_edits, char_count, char_edits = score(reference, row["text"])
                cell = totals[(group, label)]
                cell[0] += 1
                cell[1] += word_count
                cell[2] += word_edits
                cell[3] += char_count
                cell[4] += char_edits
                cell[5] += word_edits == 0
                values[label] = dict(text=row["text"], wer=word_edits / word_count,
                                     cer=char_edits / char_count)
            paired.append(dict(id=key, group=group, reference=reference,
                               base_text=values["base"]["text"], tuned_text=values["tuned"]["text"],
                               base_wer=round(values["base"]["wer"], 6),
                               tuned_wer=round(values["tuned"]["wer"], 6),
                               base_cer=round(values["base"]["cer"], 6),
                               tuned_cer=round(values["tuned"]["cer"], 6)))
        write(DEST / output_name, paired[0].keys(), paired)
    summary = []
    for group in ("dysarthria", "control", "yegor"):
        for label in ("base", "tuned"):
            clips, words_count, word_edits, chars_count, char_edits, exact = totals[(group, label)]
            summary.append(dict(group=group, model=label, clips=clips,
                                reference_words=words_count, word_edits=word_edits,
                                wer=round(word_edits / words_count, 6),
                                reference_chars=chars_count, char_edits=char_edits,
                                cer=round(char_edits / chars_count, 6), exact=exact))
    write(DEST / "summary.csv", summary[0].keys(), summary)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric in zip(axes, ("wer", "cer")):
        for offset, label, color in ((-0.18, "Исходная", "#5278ad"),
                                     (0.18, "После HDS", "#da8054")):
            model = "base" if offset < 0 else "tuned"
            values = [next(row[metric] for row in summary if row["group"] == group
                           and row["model"] == model) * 100
                      for group in ("dysarthria", "control", "yegor")]
            bars = ax.bar([i + offset for i in range(3)], values, width=0.36,
                          label=label, color=color)
            ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8)
        ax.set_xticks(range(3), ["Дизартрия", "Контроль", "Егор"])
        ax.set_ylabel(metric.upper() + ", %")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend()
    fig.suptitle("Qwen3-ASR-0.6B до и после обучения на HDS")
    fig.tight_layout()
    fig.savefig(DEST / "wer-cer-before-after.png", dpi=180)
    plt.close(fig)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
