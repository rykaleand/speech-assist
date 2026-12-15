# Отдельный опыт: обучение Qwen на голосовых брата

Это пробная персонализация `Qwen3-ASR-0.6B` **только на записях брата**. TORGO в обучении этой модели не использовался. Опыт проведён 15 декабря 2026 года локально на RTX 3060 Ti 8 ГБ.

## Данные и метод

В `data/training.csv` есть 13 русских голосовых Егора с расшифровками, проверенными Александрой. Фиксированный случайный выбор с seed 42 дал 10 записей для обучения и 3 для теста: 001, 002, 011. [Полный состав частей](split.csv) сохранён; все записи помечены `verified=true`.

Для обучения использован [официальный скрипт Qwen3-ASR SFT](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md) и исходная предобученная модель ревизии `5eb144179a02acc5e5ba31e748d22b0cf3e303b0`. Чекпоинт после обучения на TORGO не использовался. Это дообучение готовой модели, а не обучение всех её весов с нуля. Десять эпох, batch size 1, накопление градиента 4, начальный learning rate 2e-5, 30 шагов. Итоговый checkpoint локально: `results/qwen-brother-sft/checkpoints/checkpoint-30/`. В скрипте параметр `eval_strategy` при отсутствии файла валидации исправлен на `no`, как описано в [опыте TORGO](../qwen-torgo-sft/README.md). При оценке обеим версиям задан язык `Russian` и поданы одинаковые WAV-файлы.

## Результат

| Часть | Записей | Исходная WER | После обучения WER | Ошибок по словам |
| --- | ---: | ---: | ---: | ---: |
| Обучение | 10 | 100% | 0% | 22 → 0 из 22 |
| Отложенный тест | 3 | 100% | 80% | 10 → 8 из 10 |

На обучающих файлах модель точно воспроизвела все десять проверенных текстов. На новых файлах улучшение существенно меньше:

| ID | Проверенный эталон | Исходная Qwen | После обучения |
| --- | --- | --- | --- |
| 001 | Алл, иди ко мне поспи | Где твой папи | Смотреть фильм о фильме |
| 002 | Вчера? В школу ходил | Конечно | Сегодня в школе |
| 011 | Суббота | Сегодня | Суббота |

[Попарные ответы теста](paired-test.csv), [ответы на обучающих записях](paired-train.csv) и [сводная таблица](summary.csv) доступны отдельно. Совпадение на 011 может отражать запоминание слова: в обучении есть фраза 009 «Сегодня суббота». На 001 качество не улучшилось. По трём тестовым записям нельзя надёжно оценить, насколько хорошо персонализация будет работать на новых просьбах Егора. Нулевой WER на обучении показывает, что модель выучила эти записи, но сам по себе не подтверждает обобщение.

## Повторение

Нужны локальные веса `Qwen3-ASR-0.6B`, `qwen-asr`, CUDA PyTorch, FFmpeg и скрипт SFT из [инструкции предыдущего опыта](../qwen-torgo-sft/README.md). Команды из корня проекта:

```powershell
py -3.13 -m scripts.export_brother_training
py -3.13 .venv/qwen3_asr_sft.py --model_path models/Qwen3-ASR-0.6B --train_file results/qwen-brother-sft/train.jsonl --output_dir results/qwen-brother-sft/checkpoints --batch_size 1 --grad_acc 4 --epochs 10 --save_steps 30 --num_workers 0 --pin_memory 0 --persistent_workers 0
py -3.13 -m scripts.evaluate_qwen_local --model models/Qwen3-ASR-0.6B --dataset brother --ids 001 002 011 --output results/qwen-brother-sft/base-test.csv
py -3.13 -m scripts.evaluate_qwen_local --model results/qwen-brother-sft/checkpoints/checkpoint-30 --dataset brother --ids 001 002 011 --output results/qwen-brother-sft/tuned-test.csv
```

Для полного отчёта аналогично оцените ID обучающей части из `split.csv` с выходными файлами `base-train.csv` и `tuned-train.csv`, затем запустите `py -3.13 -m scripts.summarize_brother_sft`.
