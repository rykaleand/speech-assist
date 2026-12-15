"""Extract a fixed English TORGO sample from the official streaming archives."""
import argparse
import csv
import hashlib
import io
import re
import tarfile
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

BASE = "https://www.cs.toronto.edu/~complingweb/data/TORGO/"
GROUPS = ("F", "M", "FC", "MC")


def extract(group, output, limit):
    audio, prompts, rows = {}, {}, []
    with urllib.request.urlopen(f"{BASE}{group}.tar.bz2", timeout=60) as source:
        with tarfile.open(fileobj=source, mode="r|bz2") as archive:
            for entry in archive:
                parts = PurePosixPath(entry.name).parts
                if len(parts) < 4 or not entry.isfile():
                    continue
                speaker, session, kind, filename = parts[-4:]
                if not re.fullmatch(group + r"\d+", speaker) or not re.fullmatch(r"Session\d+", session, re.I):
                    continue
                item = (speaker, session, Path(filename).stem)
                if kind == "wav_headMic" and filename.lower().endswith(".wav") and entry.size < 2_000_000:
                    audio[item] = archive.extractfile(entry).read()
                elif kind == "prompts" and filename.lower().endswith(".txt") and entry.size < 1000:
                    value = archive.extractfile(entry).read().decode("utf-8", errors="replace").strip()
                    if re.fullmatch(r"[a-zA-Z][a-zA-Z ,.'?!-]+", value) and len(value.split()) >= 3 and not value.lower().endswith(".jpg"):
                        prompts[item] = value
                if item not in audio or item not in prompts:
                    continue
                data = audio.pop(item)
                reference = prompts.pop(item)
                try:
                    with wave.open(io.BytesIO(data), "rb") as wav:
                        seconds = wav.getnframes() / wav.getframerate()
                except (wave.Error, EOFError):
                    continue
                if not 0.25 <= seconds <= 29.9:
                    continue
                name = "-".join(item) + ".wav"
                (output / name).write_bytes(data)
                rows.append(dict(file=name, speaker=speaker, session=session, group=group, reference=reference,
                                 sha256=hashlib.sha256(data).hexdigest()))
                if len(rows) == limit:
                    break
    if len(rows) != limit:
        raise RuntimeError(f"{group}: found {len(rows)} of {limit} clips")
    print(f"{group}: {len(rows)} clips", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/torgo-100"))
    parser.add_argument("--per-archive", type=int, default=25)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(extract, group, args.output, args.per_archive) for group in GROUPS]
        rows = [row for job in jobs for row in job.result()]
    with (args.output / "samples.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
