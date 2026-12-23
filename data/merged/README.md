---
language:
- ru
license: cc-by-4.0
task_categories:
- text-classification
tags:
- emotion
- multi-label
- cedr
- aist
- semeval
- goemotions
- russian
- mixed
size_categories:
- 100K<n<1M
source_datasets:
- sagteam/cedr_v1
- seara/ru_go_emotions
- dair-ai/emotion
pretty_name: Mixed-RU-Emotions
---
# Mixed-RU-Emotions

## Multi-label Emotion Classification in Russian Texts

**Задача:** по русскоязычному тексту предсказать, какие из 5 базовых эмоций присутствуют: `joy`, `sadness`, `surprise`, `fear`, `anger`. Нейтральные тексты (без эмоции) кодируются вектором из нулей.

**Метрики:** macro F1 (главная), micro F1, weighted F1, subset accuracy, hamming. Сравнение с Sboev et al. (2021) по per-emotion binary macro F1 -> среднее.

**Объём:** 103 156 строк (train 72 208 / val 10 316 / test 20 632), split 70/10/20, стратификация по `dominant`.

---

## Источники

| Источник | Строк | Классы | Домен | Роль |
|---|---|---|---|---|
| **CEDR** (`sagteam/cedr_v1`) | 9 410 | 5 | LJ / Lenta / Twitter | База, эталон для сравнения с Sboev |
| **AIST** | 60 197 | 5 (`ton` 0–4) | Telegram / VK | Объём, `joy`/`anger`/`surprise` |
| **SemEval-2025 Track A** | 5 077 | 6 (`disgust` отброшен) | Twitter / соцсети | Multi-label (7.4% от источника) |
| **ruGoEmotions (simplified)** | 5 906 | 27 -> 5 | Reddit (перевод) | `joy/sadness/surprise/anger` |
| **ruGoEmotions (raw)** - `fear` + `neutral` | 33 197 | 5 + neutral | Reddit (перевод) | `fear` + `neutral` (cap 30k) |
| **emotion (EN) → перевод** | 2 362 | 6 -> 5 (`love→joy`) | Twitter (EN→RU) | `fear` (перевод) |
| **MELD → перевод** | 321 | 7 -> 1 (`fear`) | Friends (EN→RU) | `fear` (перевод) |

**Итого:** 103 156 строк -> train/val/test = **72 208 / 10 316 / 20 632**.

---

## Маппинг классов

- CEDR -> 5 (без изменений).
- AIST: `0->joy, 1->anger, 2->sadness, 3->surprise (uncertainty), 4->neutral`.
- SemEval: `disgust` отброшен.
- ruGoEmotions: жёсткий 27->5; `neutral` -> пустой.
- emotion (EN): `love->joy`; остальные 5.
- MELD: только `fear`.
- Перевод: `Helsinki-NLP/opus-mt-en-ru`.

---

## Очистка

- `clean_text_lite` (мягкая: переносы, повторы букв, пробелы).
- Дедуп по `text_clean`, `keep='first'`, приоритет CEDR.
- Фильтр длины: `len(text_clean) > 2`.

---

## Распределение (train)

| Класс | train | val | test | CEDR (ориентир) |
|---|---|---|---|---|
| neutral | 35.4% | 35.4% | 35.4% | 40% |
| joy | 18.5% | 18.5% | 18.5% | 20.9% |
| sadness | 14.3% | 14.4% | 14.4% | 18.9% |
| surprise | 13.4% | 13.6% | 13.6% | 8.1% |
| anger | 12.8% | 13.0% | 13.1% | 5.5% |
| fear | 5.6% | 5.6% | 5.6% | 7.9% |
| multi-label (≥2) | 0.49% | 0.5% | 0.5% | 1.5% |

**Ограничения:**

- **Дисбаланс:** `anger` ×2.3, `surprise` ×1.6 от CEDR (из-за AIST); `fear` 0.7× (из-за перевода); `neutral` 0.9×.
- **Multi-label 0.49%** (CEDR 1.5%) - следствие доминирования AIST (60k, 0% multi-label) и neutral (33k, 0%). Абсолютное число multi-label - **502** (282 из SemEval, 127 из CEDR, 93 из go_simplified, 0 из остальных).
- **Доменный сдвиг:** t-SNE показывает, что CEDR кластеризуется отдельно от AIST (LJ/Lenta/Twitter vs Telegram/VK).
- **Шум перевода:** `fear` из emotion/MELD - синтетический, с искажениями; после фильтров оставлено 2 362 + 321.

---

## Формат

```
text          : исходный текст
text_clean    : после clean_text_lite
labels_raw    : список индексов эмоций (как в CEDR)
source        : cedr / aist / semeval / ru_go_emotions / ru_go_emotions_raw_neutral / emotion_ru / meld_ru
is_neutral    : 0/1
dominant      : joy/sadness/surprise/fear/anger/neutral
joy..anger    : multi-hot (0/1)
```

---

## Usage

```python
from datasets import load_dataset
ds = load_dataset("slyfs/mixed-ru-emotions")
train = ds["train"]  # 72 208 rows
val   = ds["validation"]  # 10 316 rows
test  = ds["test"]  # 20 632 rows
```

---

## License

CC BY 4.0. Все источники: публичные HF-датасеты с открытыми лицензиями. Перевод: `Helsinki-NLP/opus-mt-en-ru` (Apache 2.0).

---

## Citation

```bibtex
@misc{mixed_ru_emotions,
  title={Mixed-RU-Emotions: Multi-label Emotion Classification Dataset},
  author={slyfs},
  year={2026},
  howpublished={HuggingFace Datasets: \url{https://huggingface.co/datasets/slyfs/mixed-ru-emotions}}
}
```
