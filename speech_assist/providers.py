"""Provider-specific API contracts behind one small interface."""

import base64
import json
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
    """Shared upload mechanism for OpenAI and Cloud.ru."""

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
class QwenRecognizer:
    key: str
    base_url: str
    model: str = "qwen3-asr-flash"

    def recognize(self, audio: Path, pcm: bytes) -> Recognition:
        uri = "data:audio/wav;base64," + base64.b64encode(audio.read_bytes()).decode()
        body = {
            "model": self.model,
            "input": {"messages": [{"role": "user", "content": [{"audio": uri}]}]},
            "parameters": {
                "result_format": "message",
                "asr_options": {"language": "ru", "enable_lid": True, "enable_itn": False},
            },
        }
        raw = post(
            self.base_url.rstrip("/") + "/services/aigc/multimodal-generation/generation",
            self.key, json.dumps(body).encode(), "application/json",
        )
        content = raw["output"]["choices"][0]["message"]["content"]
        text = "".join(item.get("text", "") for item in content)
        return Recognition(self.model, text, raw)


@dataclass(frozen=True)
class YandexRecognizer:
    key: str

    def recognize(self, audio: Path, pcm: bytes) -> Recognition:
        url = (
            "https://stt.api.cloud.yandex.net/speech/v1/stt:recognize"
            "?lang=ru-RU&topic=general&format=lpcm&sampleRateHertz=16000"
        )
        raw = post(url, self.key, pcm, "application/octet-stream", scheme="Api-Key")
        text = raw["result"]
        if not isinstance(text, str):
            raise ValueError("Unexpected transcription response")
        return Recognition("general", text, raw)


def build_recognizer(provider: str) -> Recognizer:
    """Read configuration only at the composition boundary."""
    if provider == "openai":
        model = os.getenv("OPENAI_MODEL", "gpt-transcribe")
        language_field = "languages[]" if model == "gpt-transcribe" else "language"
        return MultipartRecognizer(
            os.environ["OPENAI_API_KEY"], "https://api.openai.com/v1/audio/transcriptions",
            model, {"response_format": "json", language_field: "ru"},
        )
    if provider == "whisper":
        return MultipartRecognizer(
            os.environ["CLOUDRU_API_KEY"],
            "https://foundation-models.api.cloud.ru/v1/audio/transcriptions",
            os.getenv("CLOUDRU_MODEL", "openai/whisper-large-v3"),
            {"language": "ru", "response_format": "text", "temperature": "0"},
        )
    if provider == "qwen":
        return QwenRecognizer(
            os.environ["DASHSCOPE_API_KEY"],
            os.getenv("QWEN_BASE_URL", "https://ap-southeast-1.maas.qwencloudapi.com/api/v1"),
            os.getenv("QWEN_MODEL", "qwen3-asr-flash"),
        )
    if provider == "yandex":
        return YandexRecognizer(os.environ["YANDEX_API_KEY"])
    raise ValueError(f"Unknown provider: {provider}")
