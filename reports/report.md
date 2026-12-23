# Multi-Label Emotion Classification in Russian Texts: Mixed-RU-Emotions Dataset and Compact Transformer Models

**Автор:** Вячеслав Яковенко  

**Курс:** NLP-course, Autumn 2026  

**Репозиторий:** https://github.com/slyfrs/mixed-ru-emotions 

**Датасет:** https://huggingface.co/datasets/slyfs/mixed-ru-emotions 

**Модели:** 
https://huggingface.co/slyfs/rubert-tiny2-ru-mixed-emotions, 

https://huggingface.co/slyfs/rubert-base-cased-ru-mixed-emotions 

---

## Аннотация

Работа посвящена multi-label классификации пяти базовых эмоций (joy, sadness, surprise, fear, anger) в русскоязычных текстах. Основной результат - собранный датасет Mixed-RU-Emotions из 103 156 текстов (семь источников: CEDR, AIST, SemEval-2025 Track A и C, ruGoEmotions в двух конфигурациях, переведённые emotion и MELD), опубликованный на HuggingFace и Kaggle. На этом датасете обучены две компактные модели (rubert-tiny2, 29M; rubert-base-cased, 180M) в режимах full и staged fine-tuning. На тестовой части Mixed-RU-Emotions модель rubert-base-cased достигает mean macro F1 = 0.7987, на официальном тесте CEDR - 0.8780, что превышает результат ELMo-ансамбля из оригинальной статьи `Sboev et al. (2021)` (0.78) и BERTA из проекта `github.com/Niktyav/cedr_emotion_classification` (0.873). Сравнение со специализированными моделями (cointegrated/rubert-tiny2-cedr-emotion-detection, Aniemore/rubert-base-emotion-russian-cedr-m7) на обоих тестах показывает лучшие метрики у наших моделей. Дополнительно реализован inference-сервис на FastAPI с REST и MCP-эндпоинтами и веб-интерфейсом на vanilla JS.

---

## 1. Введение

Автоматическое распознавание эмоций в тексте - задача аффективных вычислений с практическими применениями в анализе отзывов, мониторинге социальных сетей, диалоговых системах. Для русского языка задача осложняется несколькими факторами: multi-label постановка (один текст может выражать несколько эмоций), развитая морфология, сильный дисбаланс классов и ограниченность размеченных корпусов.

Существующие русскоязычные датасеты либо малы (CEDR - 9 410 текстов), либо представляют собой перевод англоязычных корпусов (ruGoEmotions - перевод GoEmotions), либо размечены по несовместимым таксономиям (CEDR-M7 - 7 классов с дополнительными disgust и neutral; AIST - 5 классов с uncertainty вместо surprise/fear). Это затрудняет сравнение подходов и обучение моделей, устойчивых к доменному сдвигу.

Цель работы: собрать объединённый датасет с единой таксономией пяти эмоций, обучить на нём компактные трансформерные модели и проверить, превосходят ли они специализированные модели, обученные на CEDR или ruGoEmotions, по обобщающей способности.

Вклад работы:

1. Собран и опубликован датасет Mixed-RU-Emotions (103 156 текстов, 7 источников), с единой multi-hot разметкой по пяти эмоциям, стратифицированным разбиением 70/10/20 и подробным описанием ограничений.
2. Обучены и опубликованы две модели (rubert-tiny2, rubert-base-cased) в режиме full с per-emotion threshold tuning.
3. Проведено сравнение с двумя специализированными моделями на двух тестах (Mixed-RU-Emotions test и официальный CEDR test), показавшее лучшие метрики наших моделей.
4. Реализован inference-сервис на FastAPI с REST-эндпоинтом `/predict` (один текст или батч), MCP-эндпоинтом `/mcp` (JSON-RPC 2.0, инструмент `predict_emotions`) и веб-интерфейсом на vanilla JS.

Отличие от оригинальной работы Sboev et al. (2021): там использовался ELMo и ансамбль классических моделей на CEDR (9.4k), здесь - объединённый датасет в 11 раз больше и компактные трансформеры. Отличие от других проектов на CEDR (BERTA fine-tune, 0.873): там не было объединения источников, специализированных сравнений и inference-сервиса.

### 1.1. Команда

**Вячеслав Яковенко** - сбор и подготовка датасета (ETL, перевод), обучение моделей, сравнение со специализированными моделями, inference-сервис, отчёт.

---

## 2. Related Work

### 2.1. Детекция эмоций в русскоязычных текстах

Оригинальная работа по датасету CEDR (Sboev et al., 2021) предлагает четыре baseline: Random, Lexicon на основе словаря эмотивной лексики, SVM с символьным TF-IDF (analyzer='char', ngram_range=(4,8)) и ансамбль из пяти бинарных классификаторов поверх ELMo-эмбеддингов. Лучший результат ансамбля: mean macro F1 = 0.78 (Table 2 статьи; per-emotion: joy 0.88, sadness 0.83, surprise 0.75, fear 0.66, anger 0.77). Это число используется как основной бенчмарк в данной работе.

Датасет AIST (Kazyulina et al., 2021) содержит 50 750 сообщений из Telegram и VK с разметкой по пяти классам (joy, sadness, anger, uncertainty, neutral). Класс uncertainty не имеет прямого аналога в CEDR; при объединении он маппится в surprise, а neutral в пустой список меток.

SemEval-2025 Task 11 (Muhammad et al., 2025) включает треки по multi-label детекции эмоций для нескольких языков, включая русский. Track A содержит 6 классов (anger, disgust, fear, joy, sadness, surprise); disgust отбрасывается при объединении. Track C - кросс-языковой трек с тем же форматом меток.

RuGoEmotions (seara/ru_go_emotions) - перевод GoEmotions (Demszky et al., 2020) на русский язык. Содержит 27 классов + neutral в конфигурации simplified и 28 бинарных колонок в конфигурации raw. При объединении применяется жёсткий маппинг 27 -> 5 с отбрасыванием классов, не входящих в таксономию CEDR.

### 2.2. Трансформерные подходы

BERTA (sergeyzh, 2024) - модель сентенс-эмбеддингов, полученная дистилляцией FRIDA в LaBSE-ru-turbo (768 измерений, 12 слоёв). На ruMTEB CEDRClassification Accuracy = 0.622 без дообучения. В предыдущем проекте на CEDR fine-tune BERTA показал mean macro F1 = 0.873.

rubert-tiny2 (Kuratov & Arkhipov, 2021) - компактная модель (29M параметров, 312 измерений, 2 слоя), часто используется для эффективного инференса. rubert-base-cased (DeepPavlov, 2019) - базовая модель (180M параметров, 768 измерений, 12 слоёв).

Специализированные модели: cointegrated/rubert-tiny2-cedr-emotion-detection (6 классов: no_emotion + 5 эмоций, обучена на CEDR) и Aniemore/rubert-base-emotion-russian-cedr-m7 (7 классов CEDR-M7: anger, disgust, enthusiasm, fear, happiness, neutral, sadness).

### 2.3. Дисбаланс классов и threshold tuning

Focal Loss (Lin et al., 2017) предложен для обнаружения редких объектов и применяется в NLP при сильном дисбалансе. Per-emotion threshold tuning - простая альтернатива глобальному порогу 0.5: для каждой эмоции подбирается порог на валидации, максимизирующий per-emotion F1. В предыдущем проекте на CEDR этот приём дал прирост по редким классам (anger, fear).

### 2.4. Пробелы

Существующие работы либо используют один датасет (CEDR), либо не сравнивают обобщающую способность моделей на разных доменах. Сравнение специализированных моделей на чужих тестах затруднено несовместимостью таксономий (6/7 классов vs 5). В данной работе эти пробелы закрываются: собран объединённый датасет с единой таксономией, обучены компактные модели, проведено сравнение на двух тестах с явным маппингом таксономий специализированных моделей.

---

## 3. Model Description

### 3.1. Общая схема пайплайна

Пайплайн состоит из четырёх этапов:

1. ETL: загрузка семи источников, перевод, приведение к единой таксономии, очистка, дедупликация, стратифицированное разбиение.
2. Обучение: fine-tuning rubert-tiny2 и rubert-base-cased в режимах full и staged, с per-emotion threshold tuning.
3. Сравнение: оценка наших моделей и двух специализированных на двух тестах.
4. Инференс: FastAPI-сервис с REST и MCP-эндпоинтами, веб-интерфейс на vanilla JS.

### 3.2. Модели

Обе модели используют `AutoModelForSequenceClassification` с `num_labels=5` и `problem_type="multi_label_classification"`. Голова - `Linear(H -> 5)` + sigmoid. Функция потерь: BCE с весами классов или Focal Loss:

$$FL(p_t) = -(1 - p_t)^{\gamma} \cdot \log(p_t), \quad \gamma = 2.0$$


где p_t — вероятность истинного класса.

### 3.3. Режимы обучения

**Full fine-tuning:** все параметры модели обучаются. Для tiny2: lr = 5e-5, batch = 64, epochs = 8, loss = BCE, class_weight = none, label_smoothing = 0.1. Для base: lr = 2e-5, batch = 32, epochs = 6, loss = BCE, class_weight = pow025, label_smoothing = 0.1. Обе модели - bf16, early stopping patience = 2 по `eval_macro_f1`.

**Staged fine-tuning:** три фазы - head (энкодер заморожен, обучается только голова), top_layers (разморожены верхние N слоёв энкодера), full (все параметры). Для каждой фазы задаются свои lr и число эпох. Для tiny2 staged не использовался: модель имеет 2 слоя энкодера, и при `staged_unfreeze_layers=4` фаза top_layers вырождается в full, а фаза head тратит эпохи на бесполезное обучение головы. Для base staged также дал результат чуть хуже full, поэтому в финальные модели вошёл только full.

### 3.4. Per-emotion threshold tuning

После обучения вероятности на валидации бинаризуются по сетке порогов [0.20, 0.75] с шагом 0.05, для каждой эмоции выбирается порог, максимизирующий per-emotion F1. Найденные пороги применяются к тесту.

Для tiny2: joy 0.4, sadness 0.35, surprise 0.5, fear 0.45, anger 0.5.  
Для base: joy 0.4, sadness 0.5, surprise 0.65, fear 0.55, anger 0.65.

### 3.5. Инференс

FastAPI-сервис загружает `slyfs/rubert-tiny2-ru-mixed-emotions` при старте. Эндпоинты:

- `GET /health` - проверка состояния.
- `POST /predict` - принимает `{"text": "..."}` или `{"text": ["...", "..."]}`, возвращает массив предсказаний с вероятностями, предсказанными эмоциями и порогами. Поддерживает переопределение порога полем `threshold`.
- `POST /mcp` - JSON-RPC 2.0, методы `initialize`, `tools/list`, `tools/call` с инструментом `predict_emotions` (принимает `text` или `texts`).
- `GET /` - веб-интерфейс на vanilla JS: textarea, кнопка Predict, бары вероятностей по эмоциям, теги предсказанных эмоций, поле override threshold.

CORS разрешён для всех источников. Пороги загружаются из `thresholds.json`.

---

## 4. Dataset

### 4.1. Постановка задачи

Вход - текст на русском языке. Выход - multi-hot вектор длины 5 (joy, sadness, surprise, fear, anger). Нейтральные тексты (без эмоции) кодируются вектором из нулей. Метрики: macro F1 (главная), micro F1, weighted F1, subset accuracy, hamming loss.

### 4.2. Источники

| Источник | Строк в merged | Классы | Домен | Роль |
|---|---|---|---|---|
| CEDR (sagteam/cedr_v1) | 9 410 | 5 | LJ / Lenta / Twitter | База, эталон для сравнения с Sboev |
| AIST (локальные CSV) | 60 197 | 5 (ton 0-4) | Telegram / VK | Объём, joy/anger/surprise |
| SemEval-2025 Track A | 5 077 | 6 (disgust отброшен) | Twitter / соцсети | Multi-label (7.4% от источника) |
| ruGoEmotions (simplified) | 5 906 | 27 -> 5 | Reddit (перевод) | joy/sadness/surprise/anger |
| ruGoEmotions (raw) - fear + neutral | 33 197 | 5 + neutral | Reddit (перевод) | fear + neutral (cap 30 000) |
| emotion (EN) -> перевод | 2 362 | 6 -> 5 (love -> joy) | Twitter (EN -> RU) | fear (перевод) |
| MELD -> перевод | 321 | 7 -> 1 (fear) | Friends (EN -> RU) | fear (перевод) |

Итого 103 156 строк; train 72 208 / val 10 316 / test 20 632 (70/10/20, стратификация по dominant).

### 4.3. Маппинг классов

- CEDR -> 5 (без изменений).
- AIST: 0 -> joy, 1 -> anger, 2 -> sadness, 3 -> surprise (uncertainty), 4 -> neutral.
- SemEval: disgust отброшен.
- ruGoEmotions: жёсткий 27 -> 5; neutral -> пустой список.
- emotion (EN): love -> joy; остальные 5.
- MELD: только fear.
- Перевод: Helsinki-NLP/opus-mt-en-ru.

### 4.4. Очистка и дедупликация

- `clean_text_lite` (мягкая: переносы, повторы букв, пробелы).
- Дедупликация по `text_clean`, keep='first', приоритет CEDR -> AIST -> SemEval -> ruGoEmotions -> translated. 
- Фильтр длины: len(text_clean) > 2.

### 4.5. Распределение классов (train)

| Класс | train | val | test | CEDR (ориентир) |
|---|---|---|---|---|
| neutral | 35.4% | 35.4% | 35.4% | 40.2% |
| joy | 18.5% | 18.5% | 18.5% | 20.9% |
| sadness | 14.3% | 14.4% | 14.4% | 18.9% |
| surprise | 13.4% | 13.6% | 13.6% | 8.1% |
| anger | 12.8% | 13.0% | 13.1% | 5.5% |
| fear | 5.6% | 5.6% | 5.6% | 7.9% |
| multi-label (>=2) | 0.49% | 0.5% | 0.5% | 1.5% |

Ограничения:

- Дисбаланс: anger x2.3, surprise x1.6 от CEDR (из-за AIST); fear 0.7x (из-за перевода); neutral 0.9x.
- Multi-label 0.49% (CEDR 1.5%) - следствие доминирования AIST (60k, 0% multi-label) и neutral (33k, 0%). Абсолютное число multi-label: 502 (282 из SemEval, 127 из CEDR, 93 из go_simplified).
- Доменный сдвиг: t-SNE показывает, что CEDR кластеризуется отдельно от AIST (LJ/Lenta/Twitter vs Telegram/VK).
- Шум перевода: fear из emotion/MELD - синтетический, с искажениями; после фильтров оставлено 2 362 + 321.

### 4.6. Визуализация

Эмбеддинги rubert-tiny2 (mean-pool), PCA до 50 компонент, t-SNE до 2D на подвыборке 6 000 (стратифицированно по dominant). Наблюдения: neutral равномерно распределен; joy кластеризуется в левой нижней части; fear - в левой верхней; sadness/surprise/anger перекрываются, но тяготеют к разным областям. Выбросы (60 из 94k, 0.06%) - реальные примеры из редких поддоменов (опечатки, специфическая лексика, эмоджи), не шум; удаление не влияет на метрики.

### 4.7. Публикация

Датасет опубликован на HuggingFace (slyfs/mixed-ru-emotions) и Kaggle (datasets/vyacheslavyakovenko/mixed-ru-emotions) под лицензией CC BY 4.0. Все источники - публичные датасеты с открытыми лицензиями; перевод выполнен через Helsinki-NLP/opus-mt-en-ru (Apache 2.0).

---

## 5. Experiments

### 5.1. Метрики

Macro F1:

$$F1_{\text{macro}} = \frac{1}{K} \sum_{k=1}^{K} \frac{2 \cdot P_k \cdot R_k}{P_k + R_k}, \quad K = 5$$


где P_k, R_k - precision и recall по эмоции k. Micro F1 - агрегат по всем примерам. Weighted F1 - взвешенное по support среднее. Subset accuracy - доля примеров с полностью совпавшим multi-hot вектором. Hamming loss - доля неправильных битов.

Для сравнения с Sboev et al. (2021) используется тот же протокол: per-emotion binary macro F1, затем среднее по пяти эмоциям.

### 5.2. Experiment Setup

Обучение на RTX 5060 (8 GB VRAM), bf16, AdamW, early stopping patience = 3 по eval_macro_f1. Порог для early stopping - 0.5; после обучения per-emotion threshold tuning на валидации. Логирование параметров, метрик (val и test) и модели в MLflow (PostgreSQL backend).

### 5.3. Baselines и конкурентные подходы

- Sboev et al. (2021): Random 0.41, Lexicon 0.67, SVM TF-IDF 0.64, ELMo ensemble 0.78 (Table 2).
- Проект `github.com/Niktyav/cedr_emotion_classification` на CEDR: BERTA fine-tune 0.873.
- Специализированные модели: cointegrated/rubert-tiny2-cedr-emotion-detection (6 классов), Aniemore/rubert-base-emotion-russian-cedr-m7 (7 классов CEDR-M7).

Маппинг специализированных моделей при сравнении:

- cedr_6: по id2label, no_emotion > 0.5 -> все нули.
- cedr_m7: happiness -> joy, enthusiasm -> joy, sadness -> sadness, fear -> fear, anger -> anger; disgust и neutral не маппятся; neutral > 0.5 -> все нули.

Порог для всех моделей при сравнении - 0.5 (честное сравнение).

---

## 6. Results

### 6.1. Наши модели на Mixed-RU-Emotions

| Модель | macro F1 | micro F1 | weighted F1 | subset acc | hamming |
|---|---|---|---|---|---|
| rubert-tiny2 (full) | 0.7789 | 0.7860 | 0.7857 | 0.7954 | 0.0546 |
| rubert-base-cased (full) | 0.7991 | 0.8042 | 0.8037 | 0.8167 | 0.0503 |

Пороги per-emotion (tuned on val):

- tiny2: joy 0.4, sadness 0.35, surprise 0.5, fear 0.45, anger 0.5.
- base: joy 0.4, sadness 0.5, surprise 0.65, fear 0.55, anger 0.65.

Base лучше tiny2 на +2.0 п.п. macro F1 (ожидаемо: 180M vs 29M).

### 6.2. Сравнение со специализированными моделями

Тесты: Mixed-RU-Emotions test (20 632), официальный CEDR test (1 882). Порог 0.5 для всех.

| Модель | mixed macro F1 | CEDR macro F1 |
|---|---|---|
| our_base | 0.7987 | 0.8780 |
| our_tiny2 | 0.7749 | 0.8362 |
| spec_tiny2_cedr | 0.3426 | 0.6977 |
| spec_base_m7 | 0.2760 | 0.5438 |

Другие метрики:

| Модель | mixed micro F1 | CEDR micro F1 | mixed subset acc | CEDR subset acc |
|---|---|---|---|---|
| our_base | 0.8030 | 0.8995 | 0.8147 | 0.8990 |
| our_tiny2 | 0.7812 | 0.8620 | 0.7902 | 0.8661 |
| spec_tiny2_cedr | 0.3420 | 0.7576 | 0.4330 | 0.7752 |
| spec_base_m7 | 0.3405 | 0.6920 | 0.4432 | 0.7497 |

Per-emotion F1 на CEDR test:

| Модель | joy | sadness | surprise | fear | anger |
|---|---|---|---|---|---|
| our_base | 0.9302 | 0.9292 | 0.8793 | 0.8629 | 0.7884 |
| our_tiny2 | 0.9107 | 0.8867 | 0.7937 | 0.8502 | 0.7397 |
| spec_tiny2_cedr | 0.8319 | 0.8344 | 0.7219 | 0.6897 | 0.4105 |
| spec_base_m7 | 0.7331 | 0.8587 | 0.0000 | 0.7490 | 0.3784 |

### 6.3. Интерпретация

Наши модели превосходят специализированные на обоих тестах. На CEDR test our_base = 0.8780, что выше ELMo-ансамбля Sboev (0.78) на +9.8 п.п. и выше BERTA из другого проекта (0.873) на +0.5 п.п. На mixed test our_base = 0.7987 - в 2.9 раза выше spec_base_m7 (0.2760) и в 2.3 раза выше spec_tiny2_cedr (0.3426).

Причины проигрыша специализированных моделей:

- spec_tiny2_cedr: no_emotion маппится в нули, что снижает precision на нейтральных; порог 0.5 не оптимален (per-emotion tuning не делался); обучена на CEDR (9.4k), доменный сдвиг на mixed; anger F1 = 0.41 из-за конкуренции с no_emotion.
- spec_base_m7: в таксономии CEDR-M7 отсутствует surprise, поэтому на CEDR test (где surprise 8.1%) модель не может его предсказать (F1 = 0.00); disgust и neutral не маппятся, теряется precision; обучена на CEDR-M7 (9.4k), доменный сдвиг; anger F1 = 0.38.

Таким образом, специализированные модели проигрывают не только из-за доменного сдвига, но и частично из-за несовместимой таксономии (6/7 классов vs 5). Наша модель обучена на 5 эмоциях и на 103k, что обеспечивает лучшее обобщение.

---

## 7. SotA Justification

### 7.1. SotA на нашем датасете

На тестовой части Mixed-RU-Emotions (20 632 строки) наша модель rubert-base-cased достигает mean macro F1 = 0.7987, rubert-tiny2 - 0.7749. Среди всех протестированных моделей (включая специализированные) наши модели занимают первые две позиции.

### 7.2. SotA на задаче с previous art

На официальном тесте CEDR (1 882 строки) our_base = 0.8780 mean macro F1, что превышает:

- ELMo-ансамбль Sboev et al. (2021): 0.78 (+9.8 п.п.);
- Проект BERTA fine-tune: 0.873 (+0.5 п.п.);
- spec_tiny2_cedr: 0.6977 (+18.0 п.п.);
- spec_base_m7: 0.5438 (+33.4 п.п.).

Таким образом, our_base показывает SotA на CEDR среди всех рассмотренных подходов, включая previous art. Отметим, что сравнение с spec-моделями на CEDR test может быть не полностью симметричным (spec-модели используют другую таксономию и фиксированный порог 0.5), однако наша модель превосходит их на "родном" тесте.

---

## 8. Conclusion

В работе собран и опубликован датасет Mixed-RU-Emotions (103 156 текстов, 7 источников, 5 эмоций, multi-label), обучены и опубликованы две модели (rubert-tiny2, rubert-base-cased), проведено сравнение со специализированными моделями на двух тестах, реализован inference-сервис на FastAPI с REST и MCP-эндпоинтами и веб-интерфейсом.

Ключевые результаты:

- our_base: 0.8780 mean macro F1 на CEDR test (выше Sboev 0.78 и BERTA 0.873), 0.7987 на Mixed-RU test.
- our_tiny2: 0.8362 на CEDR test, 0.7749 на Mixed-RU test.
- Специализированные модели проигрывают на обоих тестах (0.2760-0.6977).

Ограничения:

- Доменный сдвиг: AIST доминирует (58%), CEDR 9%; модель обучена на смеси доменов.
- Дисбаланс классов: anger x2.3, surprise x1.6 от CEDR; fear 0.7x.
- Multi-label 0.49% (CEDR 1.5%) - следствие доминирования AIST и neutral.
- Шум перевода fear из emotion/MELD.
- Сравнение со специализированными моделями на CEDR test не полностью симметрично (таксономия, порог).

Future work:

- Уменьшение доменного сдвига (undersample AIST).
- Добавление multi-label примеров (вернуть simplified-конфигурацию ruGoEmotions целиком).
- Использование больших моделей (ruRoberta-large) через LoRA.
- Расширение таксономии (disgust, neutral как отдельный класс).

---

## 9. References

- Sboev, A., Naumov, A., Rybka, R. (2021). Data-Driven Model for Emotion Detection in Russian Texts. Procedia Computer Science, 190, 637-642.
- Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., Ravi, S. (2020). GoEmotions: A Dataset of Fine-Grained Emotions. ACL 2020, 4040-4054.
- Kazyulina, M., Babii, A., Malafeev, A. (2021). Emotion Classification in Russian: Feature Engineering and Analysis. AIST 2020, LNCS 12602, 135-148.
- Muhammad, S. H., et al. (2025). SemEval-2025 Task 11: Bridging the Gap in Text-Based Emotion Detection. SemEval@ACL 2025.
- Kuratov, Y., Arkhipov, M. (2019/2021). rubert-tiny2, rubert-base-cased. HuggingFace.
- Sergey Zh. (2024). BERTA: Russian and English Sentence Embeddings. HuggingFace.
- Lin, T.-Y., et al. (2017). Focal Loss for Dense Object Detection. ICCV 2017.
- CEDR: sagteam/cedr_v1. HuggingFace Datasets.
- ruGoEmotions: seara/ru_go_emotions. HuggingFace Datasets.
- emotion: dair-ai/emotion. HuggingFace Datasets.
- MELD: Poria, S., et al. (2019). MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations. ACL 2019, 527-536.
- Helsinki-NLP/opus-mt-en-ru. HuggingFace Models.
- Специализированные модели: cointegrated/rubert-tiny2-cedr-emotion-detection, Aniemore/rubert-base-emotion-russian-cedr-m7. HuggingFace Models.
