# Пробное дообучение Qwen3-ASR-0.6B на TORGO

15 декабря 2026 года локальная Qwen3-ASR-0.6B была обучена на 240 английских записях TORGO и сравнена с исходной версией на одинаковых 60 отложенных записях. Модель запускалась локально на RTX 3060 Ti 8 ГБ; API для этого опыта не использовались.

## Методика

- Выборка: [300 записей TORGO](../torgo-300/README.md), 240 для обучения (120 с дизартрией, 120 контрольных) и 60 для теста (30 и 30). Совпадающие нормализованные фразы не попадают в разные части. Участники в частях пересекаются.
- Исходная модель: `Qwen/Qwen3-ASR-0.6B`, ревизия Hugging Face `5eb144179a02acc5e5ba31e748d22b0cf3e303b0`.
- Обучение: [официальный скрипт Qwen3-ASR SFT](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md), полная настройка весов, одна эпоха, batch size 1, накопление градиента 4, начальный learning rate 2e-5, линейное уменьшение, 60 шагов. В локальной копии скрипта при отсутствии файла валидации `eval_strategy` установлен в `no`; иначе скрипт останавливался до обучения. Итоговый checkpoint — `results/qwen-torgo-sft/checkpoint-60/`.
- Оценка: одна библиотека `qwen-asr`, один локальный компьютер, параметр `language="English"`, исходная модель и обученный checkpoint на тех же файлах. Текст сравнивается по словам после приведения регистра, замены `ё` на `е` и удаления пунктуации. WER равен сумме замен, удалений и вставок, делённой на число слов эталона.

## Результаты TORGO

| Группа | Записей | Исходная WER | После обучения WER | Ошибок по словам |
| --- | ---: | ---: | ---: | ---: |
| Дизартрия | 30 | 44,8% | 35,0% | 100 → 78 из 223 |
| Контроль | 30 | 4,4% | 3,1% | 10 → 7 из 226 |

В группе с дизартрией число словесных ошибок сократилось на 22 из 100, то есть на 22% относительно исходной модели. Для этого теста качество на контрольных записях также улучшилось. Это наблюдение относится к данной небольшой выборке, а не ко всем типам дизартрии или новым дикторам.

![WER до и после обучения](wer-before-after.png)

Сохранены [сводная таблица](summary.csv) и [попарные распознавания каждой тестовой записи](torgo-paired.csv). Исходные аудио, модель и подробные журналы находятся в игнорируемой Git папке `results/`. Эталон TORGO взят из текста задания; ручная проверка каждой записи не проводилась.

## Перенос на записи брата

Обе версии также распознали 13 русских голосовых брата, которые **не использовались при обучении**. [Тексты до и после](brother-paired.csv) сохранены рядом с черновыми эталонами. По этим черновикам WER равен 100% у обеих версий. Во многих ответах модели есть похожие по звучанию или частично осмысленные слова, но точных совпадений с черновым текстом мало. Разметка `data/training.csv` имеет `verified=false`; итоговое качество нельзя утверждать до прослушивания и ручного подтверждения текста. Англоязычное обучение на TORGO не показало улучшения на этих русских фразах.

Текущий тест проверяет новые фразы уже представленных в обучении участников TORGO. Для оценки обобщения на нового человека нужен отдельный разделённый по дикторам тест. Те же 60 записей ранее использовались для сравнения облачных моделей, поэтому перед подбором гиперпараметров и финальным выводом нужен независимый закрытый тест. Разные условия локальной и облачной Qwen не позволяют напрямую приписывать разницу между их результатами дообучению.

## Повторение локальной оценки

В опыте использованы Python 3.13, `qwen-asr==0.0.6`, `torch==2.6.0+cu124`, `datasets==5.0.1` и FFmpeg. CUDA-версию PyTorch установите по [официальной инструкции](https://pytorch.org/get-started/locally/). После подготовки 300 записей выполните:

```powershell
py -3.13 -m scripts.export_qwen_training
Invoke-WebRequest https://raw.githubusercontent.com/QwenLM/Qwen3-ASR/main/finetuning/qwen3_asr_sft.py -OutFile .venv/qwen3_asr_sft.py
$sft = Get-Content .venv/qwen3_asr_sft.py -Raw
$sft = $sft.Replace('eval_strategy="steps",', 'eval_strategy="steps" if args_cli.eval_file else "no",')
Set-Content .venv/qwen3_asr_sft.py $sft -Encoding utf8
py -3.13 .venv/qwen3_asr_sft.py --model_path models/Qwen3-ASR-0.6B --train_file results/torgo-300/train.jsonl --output_dir results/qwen-torgo-sft --batch_size 1 --grad_acc 4 --epochs 1 --save_steps 60 --num_workers 0 --pin_memory 0 --persistent_workers 0
```

Затем запустите оценку:

```powershell
py -3.13 -m scripts.evaluate_qwen_local --model models/Qwen3-ASR-0.6B --dataset torgo --output results/qwen-torgo-sft/base-torgo.csv
py -3.13 -m scripts.evaluate_qwen_local --model results/qwen-torgo-sft/checkpoint-60 --dataset torgo --output results/qwen-torgo-sft/tuned-torgo.csv
py -3.13 -m scripts.evaluate_qwen_local --model models/Qwen3-ASR-0.6B --dataset brother --output results/qwen-torgo-sft/base-brother.csv
py -3.13 -m scripts.evaluate_qwen_local --model results/qwen-torgo-sft/checkpoint-60 --dataset brother --output results/qwen-torgo-sft/tuned-brother.csv
py -3.13 -m scripts.summarize_qwen_sft
```

Скрипт Qwen загружается из ветки `main`, поэтому при позднем повторении его версия может отличаться. Источник TORGO и условия использования: [University of Toronto](https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html).
