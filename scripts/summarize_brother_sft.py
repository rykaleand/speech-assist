"""Summarize the fixed 10/3 brother-only Qwen fine-tuning experiment."""
import csv
from pathlib import Path

from speech_assist.metrics import words


SOURCE = Path("results/qwen-brother-sft")
DEST = Path("research/brother-sft")


def read(name):
    with (SOURCE / name).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len({row["id"] for row in rows}) or any(row["error"] for row in rows):
        raise ValueError(f"Incomplete or repeated inference results in {name}")
    return {row["id"]: row for row in rows}


def write(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    with (SOURCE / "split.csv").open(encoding="utf-8-sig", newline="") as stream:
        split = {row["id"]: row for row in csv.DictReader(stream)}
    test_ids = {key for key, row in split.items() if row["split"] == "test"}
    if len(split) != 13 or len(test_ids) != 3 or sum(row["split"] == "train" for row in split.values()) != 10:
        raise ValueError("Expected a 10/3 split")
    DEST.mkdir(parents=True, exist_ok=True)
    write(DEST / "split.csv", ("id", "split", "reference_draft", "verified"),
          [split[key] for key in sorted(split)])
    summary = []
    for part in ("train", "test"):
        expected = {key for key, row in split.items() if row["split"] == part}
        base, tuned = read(f"base-{part}.csv"), read(f"tuned-{part}.csv")
        if set(base) != expected or set(tuned) != expected:
            raise ValueError(f"Inference results must match the {part} split")
        paired = []
        ref_words = base_edits = tuned_edits = 0
        for key in sorted(expected):
            left, right = base[key], tuned[key]
            reference = split[key]["reference_draft"]
            if left["reference"] != reference or right["reference"] != reference:
                raise ValueError(f"Reference changed for {key}")
            count = len(words(reference))
            ref_words += count
            base_edits += round(float(left["wer"]) * count)
            tuned_edits += round(float(right["wer"]) * count)
            paired.append(dict(id=key, reference_draft=reference,
                               reference_verified=split[key]["verified"],
                               base_text=left["text"], tuned_text=right["text"],
                               base_wer=left["wer"], tuned_wer=right["wer"]))
        write(DEST / f"paired-{part}.csv", paired[0].keys(), paired)
        summary.extend((dict(split=part, model="Исходная", clips=len(expected),
                             reference_words=ref_words, edits=base_edits,
                             wer=round(base_edits / ref_words, 6)),
                        dict(split=part, model="После обучения", clips=len(expected),
                             reference_words=ref_words, edits=tuned_edits,
                             wer=round(tuned_edits / ref_words, 6))))
    write(DEST / "summary.csv", summary[0].keys(), summary)
    print(summary)


if __name__ == "__main__":
    main()
