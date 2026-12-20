"""Export the fixed training set or evaluate local Qwen on both holdouts."""
import argparse
import csv
import json
from pathlib import Path

from scripts.evaluate_qwen_local import samples_brother
from speech_assist.metrics import word_error_rate, words

DATA = Path("data/conversations/call-001")
RUN = Path("results/call-001-sft")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    with (DATA / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if args.model is None:
        with (RUN / "train.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                if row["split"] == "train":
                    sample = {"audio": str((DATA / row["audio"]).resolve()),
                              "text": "language Russian<asr_text>" + row["text"]}
                    print(json.dumps(sample, ensure_ascii=False), file=stream)
        return
    if not args.output:
        parser.error("--model requires --output")
    import torch
    from qwen_asr import Qwen3ASRModel

    tests = [("call", row["id"], str(DATA / row["audio"]), row["text"])
             for row in rows if row["split"] == "test"]
    for row in samples_brother(Path("data/training.csv"), RUN / "prior-audio"):
        tests.append(("prior", row["id"], row["audio"], row["reference"]))
    model = Qwen3ASRModel.from_pretrained(str(args.model), dtype=torch.float16, device_map="cuda:0")
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["test", "id", "reference", "prediction", "reference_words", "edits"])
        for group, clip, audio, reference in tests:
            prediction = model.transcribe(audio=audio, language="Russian")[0].text
            count = len(words(reference))
            writer.writerow([group, clip, reference, prediction, count,
                             round(word_error_rate(reference, prediction) * count)])
            stream.flush()


if __name__ == "__main__":
    main()
