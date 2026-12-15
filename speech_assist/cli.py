import argparse
import csv
import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .config import KEYS, load_env, load_secrets
from .audio import prepare_audio
from .metrics import word_error_rate, words
from .providers import build_recognizer


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compare cloud ASR providers")
    parser.add_argument("--secrets-file", type=Path, help="Local YAML settings (default: secrets.yaml)")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Check key presence locally, without API requests")
    compare = sub.add_parser("compare", help="Send one recording to selected paid APIs")
    compare.add_argument("audio", type=Path)
    compare.add_argument(
        "--providers", nargs="+", choices=list(KEYS),
        default=list(KEYS),
        help="Providers to compare (default: all)",
    )
    compare.add_argument("--reference-file", type=Path, help="UTF-8 ground truth; never sent to APIs")
    compare.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    try:
        load_secrets(args.secrets_file or Path("secrets.yaml"), required=args.secrets_file is not None)
        load_env(args.env_file)
        if args.command == "check":
            for name, variable in KEYS.items():
                print(f"{name}: {'configured' if os.getenv(variable) else 'missing ' + variable}")
            return 0
        providers = list(dict.fromkeys(args.providers))
        missing = dict.fromkeys(KEYS[p] for p in providers if not os.getenv(KEYS[p]))
        if missing:
            raise ValueError("Missing keys: " + ", ".join(missing))
        reference = args.reference_file.read_text(encoding="utf-8-sig").strip() if args.reference_file else None
        if reference is not None and not words(reference):
            raise ValueError("Reference must contain words")
        run = args.output / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
        run.mkdir(parents=True, exist_ok=False)
        audio = run / "audio.wav"
        pcm, duration = prepare_audio(args.audio, audio)
        digest = hashlib.sha256(audio.read_bytes()).hexdigest()
        rows = []
        for provider in providers:
            print(f"{provider}: recognizing...", flush=True)
            start = time.monotonic()
            result = {"provider": provider, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                      "duration_seconds": duration, "audio_sha256": digest, "condition": "no_context",
                      "reference": reference, "model": "", "text": "", "wer": None, "exact_match": None}
            try:
                recognition = build_recognizer(provider).recognize(audio, pcm)
                text = recognition.text
                result.update(model=recognition.model, text=text,
                              raw_response=recognition.raw_response, status="ok")
                if reference is not None:
                    result.update(wer=word_error_rate(reference, text), exact_match=words(reference) == words(text))
                print(f"{provider}: {text}")
            except (ValueError, KeyError, TypeError, IndexError) as error:
                # Do not log request headers, audio payloads, secrets, or unexpected response bodies.
                message = str(error) if isinstance(error, ValueError) else "Unexpected API response structure"
                result.update(status="error", error=message)
                print(f"{provider}: {message}")
            result["elapsed_seconds"] = round(time.monotonic() - start, 3)
            (run / f"{provider}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            rows.append(result)
        columns = ["provider", "model", "status", "text", "reference", "wer", "exact_match", "elapsed_seconds", "duration_seconds", "error"]
        with (run / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Results: {run}")
        return int(any(row["status"] == "error" for row in rows))
    except (ValueError, OSError) as error:
        print(f"Error: {error}")
        return 2
