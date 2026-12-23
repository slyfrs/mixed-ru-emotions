# Mixed-RU-Emotions

Multi-label классификация эмоций в русскоязычных текстах: объединённый датасет, обучение компактных трансформеров, сравнение со специализированными моделями, inference-сервис.

[![Python](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Transformers](https://img.shields.io/badge/transformers-5.x-yellow?logo=huggingface&logoColor=white)](https://huggingface.co/docs/transformers/)
[![Dataset](https://img.shields.io/badge/🤗%20dataset-slyfs%2Fmixed--ru--emotions-blue)](https://huggingface.co/datasets/slyfs/mixed-ru-emotions)
[![Model tiny2](https://img.shields.io/badge/🤗%20model-rubert--tiny2--ru--mixed--emotions-orange)](https://huggingface.co/slyfs/rubert-tiny2-ru-mixed-emotions)
[![Model base](https://img.shields.io/badge/🤗%20model-rubert--base--cased--ru--mixed--emotions-orange)](https://huggingface.co/slyfs/rubert-base-cased-ru-mixed-emotions)
[![License](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

## Обзор

Задача: по русскоязычному тексту предсказать, какие из пяти эмоций присутствуют: joy, sadness, surprise, fear, anger. Нейтральные тексты кодируются вектором из нулей.

Основные артефакты:

- **Датасет Mixed-RU-Emotions**: 103 156 текстов из 7 источников (CEDR, AIST, SemEval-2025 Track A, ruGoEmotions simplified/raw, emotion -> перевод, MELD -> перевод), единая multi-hot разметка по 5 эмоциям, split 70/10/20. Опубликован на [HuggingFace](https://huggingface.co/datasets/slyfs/mixed-ru-emotions) и [Kaggle](https://www.kaggle.com/datasets/vyacheslavyakovenko/mixed-ru-emotions).
- **Модели**: rubert-tiny2 (29M) и rubert-base-cased (180M), fine-tuned на Mixed-RU-Emotions. Опубликованы на HuggingFace.
- **Сравнение** со специализированными моделями (cointegrated/rubert-tiny2-cedr-emotion-detection, Aniemore/rubert-base-emotion-russian-cedr-m7) на двух тестах (Mixed-RU test и CEDR test).
- **Inference-сервис**: FastAPI + MCP + vanilla JS UI.

## Результаты

### Наши модели (Mixed-RU-Emotions test, per-emotion thresholds)

| Модель | macro F1 | micro F1 | weighted F1 | subset acc | hamming |
|---|---|---|---|---|---|
| rubert-tiny2 (full) | 0.7789 | 0.7860 | 0.7857 | 0.7954 | 0.0546 |
| rubert-base-cased (full) | 0.7991 | 0.8042 | 0.8037 | 0.8167 | 0.0503 |

### Сравнение со специализированными (порог 0.5)

| Модель | mixed macro F1 | CEDR macro F1 |
|---|---|---|
| our_base | 0.7987 | 0.8780 |
| our_tiny2 | 0.7749 | 0.8362 |
| spec_tiny2_cedr | 0.3426 | 0.6977 |
| spec_base_m7 | 0.2760 | 0.5438 |

На CEDR test our_base = 0.8780 - выше ELMo-ансамбля Sboev et al. (0.78) на +9.8 п.п. и выше BERTA из предыдущего проекта (0.873) на +0.05 п.п.

## Датасет Mixed-RU-Emotions

| Источник | Строк | Классы | Домен |
|---|---|---|---|
| CEDR (sagteam/cedr_v1) | 9 410 | 5 | LJ / Lenta / Twitter |
| AIST | 60 197 | 5 (ton 0-4) | Telegram / VK |
| SemEval-2025 Track A | 5 077 | 6 (disgust отброшен) | Twitter |
| ruGoEmotions (simplified) | 5 906 | 27 -> 5 | Reddit (перевод) |
| ruGoEmotions (raw) — fear + neutral | 33 197 | 5 + neutral | Reddit (перевод) |
| emotion (EN) -> перевод | 2 362 | 6 -> 5 (love -> joy) | Twitter (EN -> RU) |
| MELD -> перевод | 321 | 7 -> 1 (fear) | Friends (EN -> RU) |

Итого 103 156 строк; train 72 208 / val 10 316 / test 20 632.

Распределение (train): neutral 35.4%, joy 18.5%, sadness 14.3%, surprise 13.4%, anger 12.8%, fear 5.6%, multi-label 0.49%.

Ограничения: доминирование AIST (~58%), доменный сдвиг (CEDR vs AIST), дисбаланс anger/surprise, multi-label 0.49% (CEDR 1.5%), шум перевода fear.

## Структура репозитория

```
.
├── app/                          # FastAPI inference service
│   ├── main.py                   # REST + MCP + model loading
│   ├── thresholds.json           # per-emotion thresholds (tiny2)
│   ├── requirements.txt          # app dependencies
│   ├── static/index.html         # vanilla JS UI
│   └── docs/screenshot.png
├── notebooks/
│   ├── etl_pipeline.ipynb        # сбор и очистка Mixed-RU-Emotions
│   ├── etl_translate_en.ipynb    # перевод emotion/MELD (EN -> RU)
│   ├── model_train.ipynb         # обучение tiny2/base (full/staged)
│   └── model_compare.ipynb       # сравнение со специализированными
├── data/                         # (gitignored) локальные данные
├── models/                       # (gitignored) локальные веса
├── reports/
│   └── comparison_results.csv    # результаты сравнения
├── requirements.txt              # все зависимости
├── pyproject.toml                # uv project
├── uv.lock                       # lock-файл
├── run_mlflow.py                 # запуск MLflow (PostgreSQL)
├── .env.example                  # пример DATABASE_URL
├── .gitignore
├── LICENSE.txt
└── README.md
```

## Установка

```bash
git clone https://github.com/slyfrs/mixed-ru-emotions.git
cd mixed-ru-emotions
uv venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
```

> Для GPU (RTX 50-серии, sm_120) требуется PyTorch с CUDA 12.8: `--index-url https://download.pytorch.org/whl/cu128`.

## Воспроизведение

### 1. ETL

```bash
uv run --with jupyter jupyter lab
# открыть notebooks/etl_pipeline.ipynb, запустить по ячейкам
```

### 2. Перевод (опционально)

```bash
# notebooks/etl_translate_en.ipynb - перевод emotion и MELD через Helsinki-NLP/opus-mt-en-ru
```

### 3. Обучение

```bash
# notebooks/model_train.ipynb - обучение rubert-tiny2 и rubert-base-cased
```

### 4. Сравнение

```bash
# notebooks/model_compare.ipynb - сравнение с специализированными моделями
```

### 5. MLflow (опционально)

```bash
createdb -U postgres mlflow_db
cp .env.example .env  # заполнить DATABASE_URL
python run_mlflow.py  # UI: http://127.0.0.1:5000
```

## Inference

```bash
cd app
uvicorn main:app --host 0.0.0.0 --port 8000
```

Открыть http://127.0.0.1:8000 - веб-интерфейс.

REST:

```bash
curl.exe -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary '{"text": ["Я так счастлив!", "Ненавижу эту погоду"]}'
```

MCP:

```bash
curl.exe -X POST http://127.0.0.1:8000/mcp \
  -H "Content-Type: application/json" \
  --data-binary '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

Подробнее в `app/README.md`.

## Лицензия

CC BY 4.0. Все источники - публичные датасеты с открытыми лицензиями. Перевод - Helsinki-NLP/opus-mt-en-ru (Apache 2.0).

## Цитирование

```bibtex
@misc{mixed_ru_emotions,
  title={Mixed-RU-Emotions: Multi-label Emotion Classification Dataset},
  author={slyfs},
  year={2026},
  howpublished={HuggingFace Datasets: \url{https://huggingface.co/datasets/slyfs/mixed-ru-emotions}}
}
```
