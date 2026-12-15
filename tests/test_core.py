import json
import os
import shutil
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from speech_assist.cli import main
from speech_assist.config import load_env
from speech_assist.audio import prepare_audio, wav_info
from speech_assist.metrics import word_error_rate
from speech_assist.providers import build_recognizer, Recognition


def make_wav(path, seconds=1, rate=16000):
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * rate * seconds)


class SpeechTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg not installed")
    def test_ffmpeg_converts_other_sample_rate_without_trimming(self):
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory) / "in.wav", Path(directory) / "out.wav"
            make_wav(source, seconds=2, rate=44100)
            pcm, duration = prepare_audio(source, target)
            self.assertEqual(duration, 2)
            self.assertEqual(len(pcm), 64000)

    def test_wer_handles_negation_insertions_deletions_and_normalization(self):
        self.assertAlmostEqual(word_error_rate("не хочу гулять", "хочу гулять"), 1 / 3)
        self.assertEqual(word_error_rate("хочу", "очень хочу гулять"), 2)
        self.assertEqual(word_error_rate("Ёж, идёт!", "еж идет"), 0)
        self.assertEqual(word_error_rate("да", "нет"), 1)
        self.assertIsNone(word_error_rate("", "нет"))

    def test_env_preserves_existing_environment_and_reads_quotes(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"FIRST": "existing"}, clear=True):
            env = Path(directory) / ".env"
            env.write_text('FIRST=file\nSECOND="literal$foo"\n# comment\n', encoding="utf-8")
            load_env(env)
            self.assertEqual(os.environ["FIRST"], "existing")
            self.assertEqual(os.environ["SECOND"], "literal$foo")

    def test_audio_preserved_and_long_recording_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory) / "in.wav", Path(directory) / "out.wav"
            make_wav(source)
            pcm, duration = prepare_audio(source, target)
            self.assertEqual(duration, 1)
            self.assertEqual(len(pcm), 32000)
            self.assertEqual(source.read_bytes(), target.read_bytes())
            make_wav(source, seconds=31)
            with self.assertRaises(ValueError):
                wav_info(source)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "fake", "AITUNNEL_API_KEY": "fake", "YANDEX_API_KEY": "fake"}, clear=True)
    def test_provider_requests_and_responses(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "private-name.wav"
            make_wav(audio)
            with patch("speech_assist.providers.post", return_value={"text": "привет"}) as request:
                self.assertEqual(build_recognizer("openai").recognize(audio, b"pcm").text, "привет")
                self.assertIn(b'languages[]', request.call_args.args[2])
                self.assertNotIn(b'private-name', request.call_args.args[2])
            with patch("speech_assist.providers.post", return_value={"text": "привет"}) as request:
                self.assertEqual(build_recognizer("whisper").recognize(audio, b"pcm").text, "привет")
                url, key, body, _ = request.call_args.args
                self.assertEqual(url, "https://api.aitunnel.ru/v1/audio/transcriptions")
                self.assertEqual(key, os.environ["AITUNNEL_API_KEY"])
                self.assertIn(b'name="model"\r\n\r\nwhisper-large-v3', body)
            with patch("speech_assist.providers.post", return_value={"text": "привет"}) as request:
                self.assertEqual(build_recognizer("qwen").recognize(audio, b"pcm").text, "привет")
                url, _, body, content_type = request.call_args.args
                self.assertEqual(url, "https://api.aitunnel.ru/v1/audio/transcriptions")
                self.assertIn(b'name="model"\r\n\r\nqwen3-asr-0.6b', body)
                self.assertIn(b'name="language"\r\n\r\nru', body)
                self.assertTrue(content_type.startswith("multipart/form-data;"))
            with patch("speech_assist.providers.post", return_value={"result": "привет"}) as request:
                self.assertEqual(build_recognizer("yandex").recognize(audio, b"pcm").text, "привет")
                self.assertEqual(request.call_args.args[2], b"pcm")
                self.assertEqual(request.call_args.kwargs["scheme"], "Api-Key")

    def test_comparison_continues_after_failure_and_saves_results(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"OPENAI_API_KEY": "fake", "YANDEX_API_KEY": "fake"}, clear=True):
            root = Path(directory)
            audio, ref = root / "in.wav", root / "ref.txt"
            make_wav(audio)
            ref.write_text("не хочу гулять", encoding="utf-8")
            with patch("speech_assist.cli.build_recognizer") as factory:
                factory.return_value.recognize.side_effect = [ValueError("API HTTP 403"), Recognition("general", "хочу гулять", {"result": "хочу гулять"})]
                code = main(["--env-file", str(root / "missing"), "compare", str(audio), "--providers", "openai", "yandex", "--reference-file", str(ref), "--output", str(root / "results")])
            self.assertEqual(code, 1)
            run = next((root / "results").iterdir())
            result = json.loads((run / "yandex.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(result["wer"], 1 / 3)
            self.assertFalse(result["exact_match"])
            self.assertTrue((run / "comparison.csv").exists())

    def test_missing_keys_prevent_any_upload(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True), patch("speech_assist.cli.build_recognizer") as request:
            self.assertEqual(main(["--env-file", str(Path(directory) / "missing"), "compare", "none.wav"]), 2)
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
