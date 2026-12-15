"""Export brother recordings for Qwen SFT, with a pilot split or all for training."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from speech_assist.audio import prepare_audio


SOURCE = Path("data/training.csv")
DEST = Path("results/qwen-brother-sft")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-train", action="store_true", help="Reserve future new audio as the test set")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or (Path("results/qwen-brother-clean") if args.all_train else DEST)
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        samples = list(csv.DictReader(stream))
    if len(samples) != 13 or len({row["id"] for row in samples}) != 13:
        raise ValueError("Expected 13 distinct brother recordings")
    test_ids = set() if args.all_train else set(random.Random(42).sample(sorted(row["id"] for row in samples), 3))
    output.mkdir(parents=True, exist_ok=True)
    audio_dir = output / "audio"
    audio_dir.mkdir(exist_ok=True)
    with (output / "split.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("id", "split", "reference", "verified"))
        writer.writeheader()
        for row in samples:
            writer.writerow(dict(id=row["id"], split="test" if row["id"] in test_ids else "train",
                                 reference=row["text"], verified=row["verified"]))
    for split in (("train",) if args.all_train else ("train", "test")):
        with (output / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in samples:
                if (row["id"] in test_ids) != (split == "test"):
                    continue
                source = SOURCE.parent / row["audio"]
                if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"Checksum mismatch: {source}")
                audio = audio_dir / f'{row["id"]}.wav'
                if not audio.exists():
                    prepare_audio(source, audio)
                stream.write(json.dumps({"audio": str(audio.resolve()),
                                         "text": "language Russian<asr_text>" + row["text"]},
                                        ensure_ascii=False) + "\n")
    verified = sum(row["verified"].lower() == "true" for row in samples)
    print(f"Train: {13 - len(test_ids)}, test: {len(test_ids)}"
          f" ({', '.join(sorted(test_ids))}); verified references: {verified}/13")


if __name__ == "__main__":
    main()
