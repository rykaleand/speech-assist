"""Local secrets and environment configuration."""
import os
import re
from pathlib import Path

import yaml

KEYS = {"openai": "OPENAI_API_KEY", "whisper": "CLOUDRU_API_KEY",
        "qwen": "DASHSCOPE_API_KEY", "yandex": "YANDEX_API_KEY"}


YAML_FIELDS = {
    "openai": {"api_key": KEYS["openai"], "model": "OPENAI_MODEL"},
    "whisper": {"api_key": KEYS["whisper"], "model": "CLOUDRU_MODEL"},
    "qwen": {"api_key": KEYS["qwen"], "model": "QWEN_MODEL", "base_url": "QWEN_BASE_URL"},
    "speechkit": {"api_key": KEYS["yandex"]},
}


def load_secrets(path: Path, *, required: bool = False) -> None:
    """Load nonempty settings without overriding existing environment variables."""
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        if required:
            raise ValueError(f"Secrets file not found: {path}") from None
        return
    except (yaml.YAMLError, UnicodeError):
        raise ValueError("Invalid secrets YAML") from None

    if document is None:
        return
    if not isinstance(document, dict) or document.keys() - YAML_FIELDS.keys():
        raise ValueError("Expected secrets sections: openai, whisper, qwen, speechkit")

    settings = {}
    for section, fields in document.items():
        variables = YAML_FIELDS[section]
        if not isinstance(fields, dict) or fields.keys() - variables.keys():
            raise ValueError(f"Expected {section} fields: {', '.join(variables)}")
        for field, value in fields.items():
            if not isinstance(value, str) or "\x00" in value:
                raise ValueError(f"{section}.{field} must be a string")
            if value.strip():
                settings[variables[field]] = value.strip()
    for variable, value in settings.items():
        os.environ.setdefault(variable, value)


def load_env(path: Path) -> None:
    """Load literal KEY=value entries without executing shell code."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key.strip()):
            raise ValueError("Invalid .env entry; expected KEY=value")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)
