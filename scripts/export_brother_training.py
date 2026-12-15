"""Make a fixed exploratory 10/3 split of the brother recordings for Qwen SFT."""
import csv
import hashlib
import json
import random
from pathlib import Path

from speech_assist.audio import prepare_audio


SOURCE = Path("data/training.csv")
DEST = Path("results/qwen-brother-sft")


def main():
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        samples = list(csv.DictReader(stream))
    if len(samples) != 13 or len({row["id"] for row in samples}) != 13:
        raise ValueError("Expected 13 distinct brother recordings")
    test_ids = set(random.Random(42).sample(sorted(row["id"] for row in samples), 3))
    DEST.mkdir(parents=True, exist_ok=True)
    audio_dir = DEST / "audio"
    audio_dir.mkdir(exist_ok=True)
    with (DEST / "split.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("id", "split", "reference", "verified"))
        writer.writeheader()
        for row in samples:
            writer.writerow(dict(id=row["id"], split="test" if row["id"] in test_ids else "train",
                                 reference=row["text"], verified=row["verified"]))
    for split in ("train", "test"):
        with (DEST / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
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
    print(f"Train: 10, test: 3 ({', '.join(sorted(test_ids))}); verified references: {verified}/13")


if __name__ == "__main__":
    main()
