"""Prepare paired Russian HDS speech with a phrase-disjoint 80/20 split.

Source: Kaggle mhantor/russian-voice-dataset, version 3. Audio stays in results/.
"""
import argparse
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from speech_assist.metrics import words


NAMESPACE = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_prompts(raw):
    with ZipFile(io.BytesIO(raw)) as book:
        strings_xml = ET.fromstring(book.read("xl/sharedStrings.xml"))
        strings = ["".join(node.itertext()) for node in strings_xml.findall("x:si", NAMESPACE)]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    prompts = {}
    for row in sheet.findall(".//x:sheetData/x:row", NAMESPACE)[1:]:
        cells = {}
        for cell in row.findall("x:c", NAMESPACE):
            value = cell.find("x:v", NAMESPACE)
            content = value.text if value is not None else ""
            if cell.get("t") == "s" and content:
                content = strings[int(content)]
            cells["".join(c for c in cell.get("r", "") if c.isalpha())] = content
        number = int(cells["A"])
        if number in prompts or not cells.get("B", "").strip():
            raise ValueError(f"Duplicate ID or missing transcript: {number}")
        prompts[number] = cells["B"].strip()
    if set(prompts) != set(range(1, 2001)):
        raise ValueError("Expected one transcript for each HDS ID 1..2000")
    return prompts


def split_prompts(prompts):
    groups = defaultdict(list)
    for number, prompt in prompts.items():
        key = tuple(words(prompt))
        if not key:
            raise ValueError(f"Empty normalized transcript: {number}")
        groups[key].append(number)
    shuffled = list(groups.values())
    random.Random(42).shuffle(shuffled)
    test = set()
    for group in shuffled:
        if len(test) + len(group) <= 400:
            test.update(group)
        if len(test) == 400:
            break
    if len(test) != 400:
        raise ValueError(f"Could not select 400 complete phrase groups: {len(test)}")
    assert not {tuple(words(prompts[i])) for i in test} & {
        tuple(words(prompts[i])) for i in prompts if i not in test}
    return test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("results/hds/kaggle-v3.zip"))
    parser.add_argument("--output", type=Path, default=Path("results/hds/processed"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audio_root = args.output / "audio"
    with ZipFile(args.archive) as source:
        all_prompts = read_prompts(source.read("Speeches.xlsx"))
        # ID 1501 is a 702-word, roughly 15-minute recording. Apply the
        # utterance-length rule before any training/test split.
        prompts = {number: text for number, text in all_prompts.items()
                   if len(words(text)) <= 30}
        excluded = set(all_prompts) - set(prompts)
        # Inspect both paired recordings before splitting. Three controls in
        # version 3 decode to zero samples; exclude their prompt IDs in both
        # groups so the test remains paired.
        for number in list(prompts):
            for prefix in ("Disorder Voices", "Normal Voices"):
                member = f"{prefix}/{prefix}/{number}.wav"
                try:
                    audio, sample_rate = sf.read(io.BytesIO(source.read(member)), dtype="float32")
                    duration = len(audio) / sample_rate
                    valid = 0 < duration <= 30 and np.isfinite(audio).all()
                except (KeyError, RuntimeError, ValueError):
                    valid = False
                if not valid:
                    excluded.add(number)
                    prompts.pop(number, None)
                    break
        if excluded != {382, 388, 398, 1501}:
            raise ValueError(f"Unexpected HDS exclusions: {sorted(excluded)}")
        test = split_prompts(prompts)
        required = {
            f"{prefix}/{prefix}/{number}.wav"
            for prefix, numbers in (("Disorder Voices", prompts), ("Normal Voices", test))
            for number in numbers
        }
        if not required <= set(source.namelist()):
            missing = required - set(source.namelist())
            raise ValueError(f"Missing HDS audio files: {len(missing)}")
        rows = []
        for group, prefix, numbers in (("dysarthria", "Disorder Voices", prompts),
                                        ("control", "Normal Voices", test)):
            target_dir = audio_root / group
            target_dir.mkdir(parents=True, exist_ok=True)
            for index, number in enumerate(sorted(numbers), 1):
                member = f"{prefix}/{prefix}/{number}.wav"
                target = target_dir / f"{number:04d}.wav"
                if not target.exists():
                    with source.open(member) as original, target.open("wb") as output:
                        while block := original.read(1024 * 1024):
                            output.write(block)
                digest = hashlib.sha256(target.read_bytes()).hexdigest()
                rows.append(dict(id=f"{group}-{number:04d}", prompt_id=number, group=group,
                                 split="test" if number in test else "train",
                                 audio=str(target.relative_to(args.output)),
                                 reference=prompts[number], sha256=digest))
                if index % 400 == 0:
                    print(f"{group}: {index}/{len(numbers)}", flush=True)
    with (args.output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "train.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            if row["group"] == "dysarthria" and row["split"] == "train":
                stream.write(json.dumps({"audio": str((args.output / row["audio"]).resolve()),
                                         "text": "language Russian<asr_text>" + row["reference"]},
                                        ensure_ascii=False) + "\n")
    print("Prepared 1596 dysarthric train, 400 dysarthric test, 400 control test;"
          " excluded IDs 382, 388, 398, 1501", flush=True)


if __name__ == "__main__":
    main()
