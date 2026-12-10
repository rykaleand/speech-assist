# speech-assist

Python-приложение для сравнения облачных систем распознавания русскоязычной речи:
OpenAI, Whisper large-v3 (Cloud.ru), Qwen3-ASR-Flash и Yandex SpeechKit.
Модели локально не запускаются. Первый этап — сравнение без контекста и дообучения.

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
Для Qwen укажите `qwen.base_url` из своего кабинета / примера подключения:
регион ключа и адрес сервера должны совпадать. Используется DashScope HTTP API,
не OpenAI-совместимый адрес. Для Yandex нужен секрет API-ключа сервисного аккаунта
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

Все четыре API — команда отправляет аудио провайдерам и расходует их квоты / баланс:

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
- Проверка реальными API требует действующих ключей. Пока проверены только локальные
  сценарии и обработка имитированных ответов; качество на реальных записях не измерено.

## Проверки

```powershell
python -m unittest discover -s tests -v
```

## Документация API

- [OpenAI](https://developers.openai.com/api/docs/guides/speech-to-text)
- [Cloud.ru](https://cloud.ru/docs/foundation-models/ug/topics/guides__speech-to-text)
- [Qwen](https://www.alibabacloud.com/help/en/model-studio/qwen-asr-api-reference)
- [Yandex](https://aistudio.yandex.ru/ru/docs/speechkit/stt/api/request-api)
