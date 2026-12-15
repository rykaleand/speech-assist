"""Validate new held-out Yegor recordings before any model sees them."""
import argparse
import csv
import hashlib
from pathlib import Path

from speech_assist.metrics import words


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    train = read(Path("data/training.csv"))
    test = read(args.manifest)
    if len(test) < 3 or len({row["id"] for row in test}) != len(test):
        raise ValueError("Need at least three new recordings with unique IDs")
    train_hashes = {row["sha256"].lower() for row in train}
    train_phrases = {tuple(words(row["text"])) for row in train}
    test_hashes, test_phrases = set(), set()
    for row in test:
        if row["verified"].lower() != "true" or not row["text"].strip():
            raise ValueError(f"Transcript must be verified: {row['id']}")
        source = args.manifest.parent / row["audio"]
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != row["sha256"].lower() or actual in train_hashes or actual in test_hashes:
            raise ValueError(f"Missing, changed or repeated audio: {row['id']}")
        phrase = tuple(words(row["text"]))
        if not phrase or phrase in train_phrases or phrase in test_phrases:
            raise ValueError(f"Repeated or empty phrase: {row['id']}")
        test_hashes.add(actual)
        test_phrases.add(phrase)
    print(f"Validated {len(test)} new recordings; no audio or whole-phrase overlap")


if __name__ == "__main__":
    main()
