"""Run four providers on the same TORGO recordings and retain per-request results."""
import argparse
import csv
import hashlib
import os
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from speech_assist.audio import prepare_audio, wav_info
from speech_assist.config import KEYS, load_env, load_secrets
from speech_assist.metrics import word_error_rate, words
from speech_assist.providers import build_recognizer

FIELDS = ("file", "speaker", "session", "group", "sha256", "reference", "provider", "model",
          "status", "text", "edits", "reference_words", "wer", "exact", "seconds", "error")


def evaluate(provider, recognizer, sample, audio, pcm):
    reference = sample["reference"]
    count = len(words(reference))
    start = time.monotonic()
    row = {**sample, "provider": provider, "reference_words": count}
    for attempt in range(3):
        try:
            result = recognizer.recognize(audio, pcm)
        except (ValueError, KeyError, TypeError, IndexError) as error:
            message = str(error) if isinstance(error, ValueError) else "Unexpected API response"
            if message.startswith("API HTTP 429;") and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            row.update(status="error", error=message)
        else:
            wer = word_error_rate(reference, result.text)
            row.update(status="ok", model=result.model, text=result.text, edits=round(wer * count),
                       wer=wer, exact=words(reference) == words(result.text))
        break
    row["seconds"] = round(time.monotonic() - start, 3)
    return row


def write_pcm_wav(path, pcm):
    # Rebuild the WAV container so upstream services see a standard PCM header.
    with wave.open(str(path), "wb") as target:
        target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        target.writeframes(pcm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/torgo-100"))
    parser.add_argument("--providers", nargs="+", choices=list(KEYS), default=list(KEYS))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path, help="Subset manifest, with audio paths relative to --data")
    parser.add_argument("--reuse", type=Path, help="Reuse successful matching English benchmark responses")
    args = parser.parse_args()
    load_secrets(Path("secrets.yaml"))
    load_env(Path(".env"))
    missing = {KEYS[provider] for provider in args.providers if not os.getenv(KEYS[provider])}
    if missing:
        parser.error("Missing keys: " + ", ".join(sorted(missing)))
    recognizers = {provider: build_recognizer(provider, language="en") for provider in args.providers}
    with (args.manifest or args.data / "samples.csv").open(encoding="utf-8-sig", newline="") as stream:
        samples = list(csv.DictReader(stream))
    cached = {}
    if args.reuse:
        with args.reuse.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["status"] == "ok":
                    cached[(row["file"], row["sha256"], row["reference"], row["provider"])] = row
    prepared = args.data / "prepared"
    prepared.mkdir(exist_ok=True)
    jobs = []
    for sample in samples:
        source = args.data / sample["file"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != sample["sha256"]:
            raise ValueError(f"Checksum mismatch: {source}")
        audio = prepared / f'{sample["sha256"]}.wav'
        pcm, _ = wav_info(audio) if audio.exists() else prepare_audio(source, audio)
        canonical = audio.with_suffix(".canonical.wav")
        write_pcm_wav(canonical, pcm)
        jobs.append((sample, canonical, pcm))

    output = args.output or args.data / "comparison.csv"
    with output.open("x", encoding="utf-8-sig", newline="") as stream, ThreadPoolExecutor(max_workers=8) as pool:
        report = csv.DictWriter(stream, fieldnames=FIELDS)
        report.writeheader()
        futures = []
        reused = 0
        for sample, audio, pcm in jobs:
            for provider, recognizer in recognizers.items():
                key = (sample["file"], sample["sha256"], sample["reference"], provider)
                previous = cached.get(key)
                model = getattr(recognizer, "model", "general")
                if previous and previous["model"] == model:
                    report.writerow(previous)
                    reused += 1
                else:
                    futures.append(pool.submit(evaluate, provider, recognizer, sample, audio, pcm))
        stream.flush()
        print(f"Reused {reused}; new requests {len(futures)}", flush=True)
        for index, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            report.writerow(row)
            stream.flush()
            if index % 20 == 0 or index == len(futures):
                print(f"{index}/{len(futures)}", flush=True)


if __name__ == "__main__":
    main()
