# Подготовка будущей проверки модели, обученной на всех 13 записях

## Зафиксировано до получения нового теста

Для оценки на имеющихся 13 записях уже проведён [эксперимент 10/3](../brother-sft/README.md): три записи были исключены из обучения, WER на них изменился со 100% до 80%. Этот документ относится к **другому** чекпоинту, обученному позже на всех 13 записях. У него нет отложенного теста среди этих 13. Для проверки именно этого чекпоинта требуется новое аудио Егора, которого нет среди `data/audio/001`–`013`. Ожидаемые три новые записи дадут разделение 13/3, приблизительно 80/20.

Обучающая выборка: все 13 записей `data/training.csv` с проверенными Александрой текстами. Скрипт `scripts/export_brother_training.py --all-train --output results/qwen-brother-clean` проверяет SHA-256 исходного аудио и создаёт `train.jsonl`. Контрольная сумма этого манифеста: `4f99392572aa4ae692c20f632ec055eac85dd740a057753880ea4b258b3e5cd7`.

Начальная модель: исходная предобученная `Qwen/Qwen3-ASR-0.6B`, ревизия Hugging Face `5eb144179a02acc5e5ba31e748d22b0cf3e303b0`; SHA-256 `models/Qwen3-ASR-0.6B/model.safetensors`: `79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea`. Чекпоинт TORGO и чекпоинт пилота 10/3 не являются исходными весами этого опыта.

Обучение завершено. Чекпоинт находится в `results/qwen-brother-clean/checkpoints/checkpoint-40/`; SHA-256 его `model.safetensors`: `9e406df4f9ba7dc5be3cebb7ec9c87c3bec822e4c1331619201ed2e62f323720`. Папка `results/` исключена из Git из-за размера весов и локальных аудио.

Параметры обучения зафиксированы заранее: одна GPU RTX 3060 Ti 8 ГБ, 10 эпох, batch size 1, gradient accumulation 4, начальный learning rate 2e-5 с линейным уменьшением, `language Russian<asr_text>`, 40 шагов. Используется [официальный скрипт Qwen3-ASR SFT](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md) с исправлением `eval_strategy="no"` при отсутствии файла валидации. SHA-256 локальной копии скрипта: `1d70baea4adc8871aa2cb3088983383ab5fe5ba15891ba736351a721cb6f879b`. Команда:

```powershell
py -3.13 -m scripts.export_brother_training --all-train --output results/qwen-brother-clean
py -3.13 .venv/qwen3_asr_sft.py --model_path models/Qwen3-ASR-0.6B --train_file results/qwen-brother-clean/train.jsonl --output_dir results/qwen-brother-clean/checkpoints --batch_size 1 --grad_acc 4 --epochs 10 --save_steps 40 --num_workers 0 --pin_memory 0 --persistent_workers 0
```

## Проверка после получения новых записей

До запуска распознавания нужно сохранить аудио и дословные проверенные расшифровки новых фраз, зафиксировать ID и SHA-256. Манифест CSV содержит `id,audio,text,verified,sha256` с путями аудио относительно CSV. `scripts.validate_brother_clean_test --manifest <путь.csv>` проверяет контрольные суммы, отсутствие повторных аудио и совпадающих целых фраз с обучением. Затем исходная и обученная модели получат одинаковые 16 кГц mono PCM WAV с языком `Russian`. Основной показатель — суммарный WER по всем словам тестовых фраз; дополнительно сохраняются ответы по каждой записи. Параметры модели и обработки аудио после просмотра ответов не меняются. Три записи дают только предварительную оценку; больший новый тест уменьшит влияние одной короткой фразы.

До получения нового теста итоговой цифры WER для этого опыта нет.
