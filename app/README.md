# Mixed-RU-Emotions - Inference Service

[![Python](https://img.shields.io/badge/python-3.12%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Transformers](https://img.shields.io/badge/transformers-4.47-yellow?logo=huggingface&logoColor=white)](https://huggingface.co/docs/transformers/)
[![Model](https://img.shields.io/badge/🤗%20model-slyfs%2Frubert--tiny2--ru--mixed--emotions-orange)](https://huggingface.co/slyfs/rubert-tiny2-ru-mixed-emotions)
[![Dataset](https://img.shields.io/badge/🤗%20dataset-slyfs%2Fmixed--ru--emotions-blue)](https://huggingface.co/datasets/slyfs/mixed-ru-emotions)
[![License](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

Lightweight inference microservice for **multi-label emotion classification** in Russian texts.  
Model: [`slyfs/rubert-tiny2-ru-mixed-emotions`](https://huggingface.co/slyfs/rubert-tiny2-ru-mixed-emotions) (rubert-tiny2, 29M) trained on [`slyfs/mixed-ru-emotions`](https://huggingface.co/datasets/slyfs/mixed-ru-emotions).

**Emotions:** `joy`, `sadness`, `surprise`, `fear`, `anger` (multi-label; neutral = all zeros).

![Screenshot](docs/screenshot.jpg)

---

## Features

- **REST API** - `POST /predict` accepts a single text or a batch (list of strings).
- **MCP endpoint** - `POST /mcp` (JSON-RPC 2.0) exposes tool `predict_emotions` for LLM agents (Cursor, Claude Desktop, etc.).
- **Vanilla JS UI** - single `index.html`, no build step, per-emotion probability bars.
- **Per-emotion thresholds** - tuned on validation (`thresholds.json`), overridable per request.
- **CORS enabled** - ready for demo frontends on another port.
- **CPU / CUDA** - auto-detects device.

---

## Project structure
```text
app/
├── main.py # FastAPI + MCP + model loading
├── thresholds.json # per-emotion thresholds (tiny2)
├── requirements.txt # dependencies
├── static/
│ └── index.html # vanilla JS + inline CSS
└── README.md # this file
```
---

## Quick start

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r app/requirements.txt

# CUDA 12.8:
pip install torch --index-url https://download.pytorch.org/whl/cu128
# CPU:
pip install torch

```

### 2. Run

```bash
cd app
uvicorn main:app --host 0.0.0.0 --port 8000
```
Open http://127.0.0.1:8000 - the UI loads automatically.

First start downloads the model (120 MB) from HuggingFace and caches it locally.

### 3. Environment variables (optional)
```text
Variable	Default	Description
MODEL_NAME	slyfs/rubert-tiny2-ru-mixed-emotions	HF model id (or local path)
MAX_LENGTH	128	Max tokens for tokenizer
```

### 4. API

`GET /health`

```json
{"status": "ok", "model": "slyfs/rubert-tiny2-ru-mixed-emotions", "device": "cuda"}
```

`POST /predict`

Single text:
```json
{"text": "Я так счастлив сегодня!"}
```
Batch:
```json
{"text": ["Я так счастлив!", "Ненавижу эту погоду", "Не знаю, что и думать"]}
```
Optional threshold override:
```json
{"text": "Я так счастлив!", "threshold": 0.5}
```
Response:
```json
{
  "predictions": [
    {
      "text": "Я так счастлив сегодня!",
      "scores": {"joy": 0.92, "sadness": 0.058, "surprise": 0.041, "fear": 0.048, "anger": 0.047},
      "predicted": ["joy"],
      "thresholds": {"joy": 0.4, "sadness": 0.35, "surprise": 0.5, "fear": 0.45, "anger": 0.5}
    }
  ],
  "is_single": false
}
```
`is_single` is `true` if a string was sent, `false` for a list.

`POST /mcp` (JSON-RPC 2.0)
Supported methods: `initialize`, `tools/list`, `tools/call`.

List tools:
```json
{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
```
Call tool:
```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "predict_emotions",
    "arguments": {"text": "Я так счастлив!"}
  }
}
```

Tool `predict_emotions` accepts `text` (string) or `texts` (list of strings). Result content is a list of JSON-encoded predictions.

---
### 5. Testing

From Python (recommended, avoids shell quoting issues)

```python
import requests

r = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"text": ["Я так счастлив!", "Ненавижу эту погоду", "Не знаю, что и думать"]},
)
print(r.json())
```

---

### License

Code: CC BY 4.0 (same as dataset/model).