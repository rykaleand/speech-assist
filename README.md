# speech-assist

Python-приложение для сравнения облачных систем распознавания русскоязычной речи:
OpenAI, Whisper Large V3 и Qwen3-ASR 0.6B (оба через AI Tunnel) и Yandex SpeechKit.
Основная команда сравнивает облачные API. Отдельный исследовательский эксперимент запускает и дообучает Qwen локально.

## Запуск

Нужны Python 3.11+ и FFmpeg в PATH для преобразования записей диктофона.
Откройте терминал в папке проекта:

```powershell
python -m pip install .
if (-not (Test-Path secrets.yaml)) { Copy-Item secrets.example.yaml secrets.yaml }
```

Заполните поля `api_key` в локальном `secrets.yaml`.
Можно указать другой путь через `--secrets-file` перед командой. Приоритет настроек
у переменных окружения, затем у YAML. Локальный `.env` используется как резервный источник.
Для Qwen и Whisper укажите общий ключ AI Tunnel в `qwen.api_key` или переменной `AITUNNEL_API_KEY`.
При переходе со старого шаблона удалите `qwen.base_url` и `whisper.api_key`,
а для моделей укажите `qwen3-asr-0.6b` и `whisper-large-v3` соответственно.
Для Yandex нужен секрет API-ключа сервисного аккаунта
с ролью `ai.speechkit-stt.user` и областью `yc.ai.speechkitStt.execute`.

Проверить наличие ключей без сетевых обращений (валидность и баланс не проверяются):

```powershell
python -m speech_assist check
```

Тестовые записи лежат в `data/audio/`, разметка — в `data/training.csv`.
Запуск одной записи через OpenAI:

```powershell
python -m speech_assist compare data/audio/001.m4a --providers openai
```

По умолчанию сравниваются OpenAI, Whisper, Qwen и Yandex SpeechKit. Команда отправляет аудио провайдерам и расходует их квоты.

```powershell
python -m speech_assist compare data/audio/001.m4a
```

Для оценки сохраните дословную правильную расшифровку в UTF-8-файл `data/001.txt`:

```powershell
python -m speech_assist compare data/audio/001.m4a --reference-file data/001.txt
```

Эталон не передаётся распознавателям. Имя исходного файла также не передаётся.
Всем системам отправляется одна и та же подготовленная запись: PCM WAV, mono,
16 бит, 16000 Гц; Yandex получает её PCM-данные без WAV-заголовка.
Это сравнение систем вместе с их настройками API, а не только архитектур моделей.

## Результаты

Каждый запуск создаёт новую папку `results/<UTC-время>-<идентификатор>/`:

- `audio.wav` — общая запись, использованная во всех запросах
- `openai.json`, `whisper.json`, `qwen.json`, `yandex.json` — текст, ответ API,
  модель, время запроса, длительность, SHA-256 аудио, ошибки и метрики
- `comparison.csv` — общая таблица, открываемая в Excel

При наличии эталона вычисляются WER и совпадение нормализованной фразы.
Нормализация: нижний регистр, ё → е, без пунктуации. WER может превышать 1;
он не оценивает сохранение смысла. Отдельно проверяйте отрицания, имена и просьбы.
Git включает набор записей из `data/`. Папка `results/` и локальные файлы
`secrets.yaml` и `.env` исключены из Git.

## Ограничения первого этапа

- Одна запись за запуск, не длиннее 30 секунд: используется короткий API SpeechKit v1.
- Запись не обрезается автоматически. Длинные записи нужно разделить.
- Готовый WAV нужного формата обрабатывается без FFmpeg.
- Обращения последовательные, без повторных попыток, чтобы не повторять платные запросы.
- Ошибка одного провайдера сохраняется и не мешает остальным. Код выхода: 0 — успех,
  1 — ошибка API, 2 — ошибка настройки / входных данных.
- Проверка реальными API требует действующих ключей. Качество на TORGO и
  голосовых брата измерено в отдельных экспериментах.

## Проверки

```powershell
python -m unittest discover -s tests -v
```

## Эксперимент TORGO

[Методика, таблица и графики сравнения четырёх моделей](research/torgo/README.md).

[Сравнение локальной Qwen до и после обучения на 240 записях TORGO](research/qwen-torgo-sft/README.md).

[Эксперимент 10/3: Qwen обучена на голосовых Егора и проверена на отложенных записях](research/brother-sft/README.md).

[Подготовка будущей проверки отдельной модели, обученной на всех 13 записях](research/brother-clean/PROTOCOL.md).

[Сводка первых двух опытов и постановка проверки на русском корпусе HDS](research/next-experiment.md).

[Русскоязычный HDS: адаптация Qwen и перенос на голосовые Егора](research/hds/README.md).

## Документация API

- [OpenAI](https://developers.openai.com/api/docs/guides/speech-to-text)
- [Cloud.ru](https://aitunnel.ru/models/whisper-large-v3)
- [Qwen](https://aitunnel.ru/docs/speech-to-text)
- [Yandex](https://aistudio.yandex.ru/ru/docs/speechkit/stt/api/request-api)
