"""Export TORGO split files for the official Qwen3-ASR fine-tuning script."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/torgo-300"))
    args = parser.parse_args()
    for split in ("train", "test"):
        source = args.data / f"{split}.csv"
        target = args.data / f"{split}.jsonl"
        with source.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"No records in {source}")
        with target.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                audio = (args.data / row["file"]).resolve()
                if not audio.is_file() or not row["reference"].strip():
                    raise ValueError(f"Missing audio or transcript for {row['file']}")
                record = {
                    "audio": str(audio),
                    "text": "language English<asr_text>" + row["reference"].strip(),
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} records -> {target}")


if __name__ == "__main__":
    main()
