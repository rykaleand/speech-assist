"""Create a reproducible 240/60 split, grouping identical normalized prompts."""
import csv
import random
from collections import defaultdict
from pathlib import Path
from speech_assist.metrics import words

root = Path("results/torgo-300")
with (root / "samples.csv").open(encoding="utf-8-sig", newline="") as stream:
    samples = list(csv.DictReader(stream))
assert len(samples) == 300
groups = defaultdict(list)
for row in samples:
    groups[tuple(words(row["reference"]))].append(row)
items = list(groups.items())
random.Random(42).shuffle(items)
# A two-dimensional subset sum yields exactly 30 dysarthric and 30 control clips.
reachable = {(0, 0): ()}
for index, (_, rows) in enumerate(items):
    dysarthric = sum(row["group"] in ("F", "M") for row in rows)
    control = len(rows) - dysarthric
    for (left, right), chosen in list(reachable.items()):
        target = (left + dysarthric, right + control)
        if target[0] <= 30 and target[1] <= 30 and target not in reachable:
            reachable[target] = chosen + (index,)
if (30, 30) not in reachable:
    raise ValueError("Cannot create balanced 60-clip test without splitting identical prompts")
selected = set(reachable[(30, 30)])
test = [row for index, (_, rows) in enumerate(items) if index in selected for row in rows]
train = [row for index, (_, rows) in enumerate(items) if index not in selected for row in rows]
assert len(train) == 240 and len(test) == 60
assert not {tuple(words(row["reference"])) for row in train} & {tuple(words(row["reference"])) for row in test}
for split, rows in (("train", train), ("test", test)):
    with (root / f"{split}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["file"]))
    print(split, len(rows), flush=True)
