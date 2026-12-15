"""Evaluate a local Qwen3-ASR checkpoint on TORGO or the brother recordings.

Each completed row is flushed immediately; rerun with the same output to resume.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from qwen_asr import Qwen3ASRModel

from speech_assist.audio import prepare_audio
from speech_assist.metrics import word_error_rate, words


FIELDS = ("id", "audio", "reference", "reference_verified", "text", "wer", "seconds", "error")


def samples_torgo(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            # Official SFT manifest prepends a task marker to the transcript.
            reference = item["text"].split("<asr_text>", 1)[1]
            audio = Path(item["audio"])
            yield dict(id=audio.stem, audio=str(audio), reference=reference,
                       reference_verified="corpus_prompt")


def samples_brother(path, prepared):
    prepared.mkdir(parents=True, exist_ok=True)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            source = (path.parent / item["audio"]).resolve()
            audio = prepared / f'{item["id"]}.wav'
            if not audio.exists():
                prepare_audio(source, audio)
            yield dict(id=item["id"], audio=str(audio), reference=item["text"],
                       reference_verified=item["verified"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", choices=("torgo", "brother"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, default=Path("results/torgo-300/test.jsonl"))
    parser.add_argument("--brother-file", type=Path, default=Path("data/training.csv"))
    parser.add_argument("--ids", nargs="+", help="Evaluate only these recording IDs")
    args = parser.parse_args()
    samples = list(samples_torgo(args.test_file) if args.dataset == "torgo"
                   else samples_brother(args.brother_file, args.output.parent / "audio"))
    if args.ids:
        wanted = set(args.ids)
        samples = [sample for sample in samples if sample["id"] in wanted]
        if {sample["id"] for sample in samples} != wanted:
            parser.error("Unknown recording ID in --ids")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.output.exists():
        with args.output.open(encoding="utf-8-sig", newline="") as stream:
            completed = {row["id"] for row in csv.DictReader(stream) if not row["error"]}
    model = Qwen3ASRModel.from_pretrained(
        str(args.model), dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu")
    with args.output.open("a", encoding="utf-8-sig" if not args.output.exists() else "utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not completed and stream.tell() == 0:
            writer.writeheader()
        for index, sample in enumerate(samples, 1):
            if sample["id"] in completed:
                continue
            start = time.monotonic()
            try:
                result = model.transcribe(audio=sample["audio"],
                                          language="English" if args.dataset == "torgo" else "Russian")
                hypothesis = result[0].text
                error = ""
            except Exception as exc:
                hypothesis, error = "", f"{type(exc).__name__}: {exc}"
            row = {**sample, "text": hypothesis,
                   "wer": word_error_rate(sample["reference"], hypothesis) if not error else "",
                   "seconds": round(time.monotonic() - start, 3), "error": error}
            writer.writerow(row)
            stream.flush()
            print(f"{index}/{len(samples)} {sample['id']} WER={row['wer']} {error}", flush=True)


if __name__ == "__main__":
    main()
