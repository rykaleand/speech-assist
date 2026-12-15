"""Provider-specific API contracts behind one small interface."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .transport import multipart, post


@dataclass(frozen=True)
class Recognition:
    model: str
    text: str
    raw_response: object


class Recognizer(Protocol):
    def recognize(self, audio: Path, pcm: bytes) -> Recognition: ...


@dataclass(frozen=True)
class MultipartRecognizer:
    """Recognizer for multipart transcription APIs."""

    key: str
    url: str
    model: str
    options: dict[str, str]

    def recognize(self, audio: Path, pcm: bytes) -> Recognition:
        body, content_type = multipart({"model": self.model, **self.options}, audio.read_bytes())
        raw = post(self.url, self.key, body, content_type)
        text = raw if isinstance(raw, str) else raw["text"]
        if not isinstance(text, str):
            raise ValueError("Unexpected transcription response")
        return Recognition(self.model, text, raw)


@dataclass(frozen=True)
class YandexRecognizer:
    key: str
    locale: str = "ru-RU"

    def recognize(self, audio: Path, pcm: bytes) -> Recognition:
        url = (
            "https://stt.api.cloud.yandex.net/speech/v1/stt:recognize"
            f"?lang={self.locale}&topic=general&format=lpcm&sampleRateHertz=16000"
        )
        raw = post(url, self.key, pcm, "application/octet-stream", scheme="Api-Key")
        text = raw["result"]
        if not isinstance(text, str):
            raise ValueError("Unexpected transcription response")
        return Recognition("general", text, raw)


def build_recognizer(provider: str, *, language: str = "ru") -> Recognizer:
    """Read configuration only at the composition boundary."""
    if provider == "openai":
        model = os.getenv("OPENAI_MODEL", "gpt-transcribe")
        language_field = "languages[]" if model == "gpt-transcribe" else "language"
        return MultipartRecognizer(
            os.environ["OPENAI_API_KEY"], "https://api.openai.com/v1/audio/transcriptions",
            model, {"response_format": "json", language_field: language},
        )
    if provider in ("whisper", "qwen"):
        model = (
            os.getenv("WHISPER_MODEL", "whisper-large-v3")
            if provider == "whisper"
            else os.getenv("QWEN_MODEL", "qwen3-asr-0.6b")
        )
        return MultipartRecognizer(
            os.environ["AITUNNEL_API_KEY"],
            "https://api.aitunnel.ru/v1/audio/transcriptions",
            model, {"language": language, "response_format": "json"},
        )
    if provider == "yandex":
        return YandexRecognizer(os.environ["YANDEX_API_KEY"], {"ru": "ru-RU", "en": "en-US"}[language])
    raise ValueError(f"Unknown provider: {provider}")
