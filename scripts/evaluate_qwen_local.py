"""Evaluate a local Qwen3-ASR checkpoint on TORGO, HDS, or brother recordings.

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


def samples_hds(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            if item["split"] == "test":
                audio = path.parent / item["audio"]
                yield dict(id=item["id"], audio=str(audio), reference=item["reference"],
                           reference_verified="corpus_prompt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", choices=("torgo", "brother", "hds"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, default=Path("results/torgo-300/test.jsonl"))
    parser.add_argument("--brother-file", type=Path, default=Path("data/training.csv"))
    parser.add_argument("--hds-file", type=Path, default=Path("results/hds/processed/manifest.csv"))
    parser.add_argument("--ids", nargs="+", help="Evaluate only these recording IDs")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.dataset == "torgo":
        samples = list(samples_torgo(args.test_file))
    elif args.dataset == "hds":
        samples = list(samples_hds(args.hds_file))
    else:
        samples = list(samples_brother(args.brother_file, args.output.parent / "audio"))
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
        pending = [sample for sample in samples if sample["id"] not in completed]
        for offset in range(0, len(pending), args.batch_size):
            batch = pending[offset:offset + args.batch_size]
            start = time.monotonic()
            try:
                result = model.transcribe(
                    audio=[sample["audio"] for sample in batch] if len(batch) > 1 else batch[0]["audio"],
                    language="English" if args.dataset == "torgo" else "Russian")
                if len(result) != len(batch):
                    raise ValueError("Wrong number of model outputs")
                answers = [(item.text, "") for item in result]
            except Exception as exc:
                if len(batch) == 1:
                    answers = [("", f"{type(exc).__name__}: {exc}")]
                else:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    answers = []
                    print(f"Batch failed at {offset}; retrying individually: {type(exc).__name__}", flush=True)
                    for sample in batch:
                        try:
                            answer = model.transcribe(
                                audio=sample["audio"],
                                language="English" if args.dataset == "torgo" else "Russian")
                            answers.append((answer[0].text, ""))
                        except Exception as retry_exc:
                            answers.append(("", f"{type(retry_exc).__name__}: {retry_exc}"))
            elapsed = (time.monotonic() - start) / len(batch)
            for index, (sample, (hypothesis, error)) in enumerate(zip(batch, answers), offset + 1):
                row = {**sample, "text": hypothesis,
                       "wer": word_error_rate(sample["reference"], hypothesis) if not error else "",
                       "seconds": round(elapsed, 3), "error": error}
                writer.writerow(row)
                stream.flush()
                if index % 20 == 0 or index == len(pending) or error:
                    print(f"{index}/{len(pending)} {sample['id']} WER={row['wer']} {error}", flush=True)


if __name__ == "__main__":
    main()
