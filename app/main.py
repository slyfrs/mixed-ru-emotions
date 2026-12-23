"""
FastAPI inference service for Mixed-RU-Emotions (rubert-tiny2).

Endpoints:
  GET  /              - index.html (vanilla JS demo)
  GET  /health        - health check
  POST /predict       - REST: one text or list of texts
  POST /mcp           - MCP (JSON-RPC 2.0): tool `predict_emotions`

Run:
  uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import json
import os
from pathlib import Path
from typing import List, Union

import torch
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = os.getenv("MODEL_NAME", "slyfs/rubert-tiny2-ru-mixed-emotions")
MAX_LENGTH = int(os.getenv("MAX_LENGTH", 128))
EMOTIONS = ["joy", "sadness", "surprise", "fear", "anger"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- загрузка модели ---
print(f"[startup] loading model: {MODEL_NAME} on {DEVICE}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(DEVICE).eval()

# --- thresholds ---
_thr_path = Path(__file__).parent / "thresholds.json"
if _thr_path.exists():
    with open(_thr_path, encoding="utf-8") as f:
        THRESHOLDS = json.load(f)
    print(f"[startup] thresholds: {THRESHOLDS}")
else:
    THRESHOLDS = {e: 0.5 for e in EMOTIONS}
    print("[startup] thresholds: default 0.5")

app = FastAPI(title="Mixed-RU-Emotions Inference", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount(
    "/static",
    StaticFiles(directory=str(Path(__file__).parent / "static")),
    name="static",
)


# --- pydantic ---
class PredictRequest(BaseModel):
    text: Union[str, List[str]]
    threshold: Union[float, None] = None  # if None -> per-emotion


# --- inference ---
@torch.no_grad()
def predict_texts(texts: List[str]) -> List[dict]:
    if not texts:
        return []
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    ).to(DEVICE)
    logits = model(**enc).logits
    probs = torch.sigmoid(logits).cpu().float().numpy()
    results = []
    for i, text in enumerate(texts):
        scores = {e: float(probs[i, j]) for j, e in enumerate(EMOTIONS)}
        if PredictRequest.model_fields and False:
            pass
        # threshold: per-emotion by default
        predicted = [e for e in EMOTIONS if scores[e] > THRESHOLDS[e]]
        results.append(
            {
                "text": text,
                "scores": scores,
                "predicted": predicted,
                "thresholds": THRESHOLDS,
            }
        )
    return results


# --- REST ---
@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": str(DEVICE)}


@app.post("/predict")
def predict(req: PredictRequest):
    is_single = isinstance(req.text, str)
    texts = [req.text] if is_single else list(req.text)
    results = predict_texts(texts)
    # если переопределён порог применить
    if req.threshold is not None:
        for r in results:
            r["predicted"] = [e for e in EMOTIONS if r["scores"][e] > req.threshold]
            r["thresholds"] = {e: req.threshold for e in EMOTIONS}
    return {"predictions": results, "is_single": is_single}


# --- MCP (JSON-RPC 2.0) ---
MCP_TOOLS = [
    {
        "name": "predict_emotions",
        "description": "Predict emotions (joy, sadness, surprise, fear, anger) for Russian text. Multi-label.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Russian text"},
                "texts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Batch of texts",
                },
            },
            "oneOf": [{"required": ["text"]}, {"required": ["texts"]}],
        },
    }
]


@app.post("/mcp")
async def mcp_endpoint(request: Request):
    """Minimal MCP server (JSON-RPC 2.0). Supports tools/list, tools/call, initialize."""
    try:
        body = await request.json()
    except Exception:
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32700, "message": "Parse error"},
        }

    method = body.get("method")
    rpc_id = body.get("id")
    params = body.get("params", {})

    def ok(result):
        return {"jsonrpc": "2.0", "id": rpc_id, "result": result}

    def err(code, message):
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": code, "message": message},
        }

    if method == "initialize":
        return ok(
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mixed-ru-emotions-mcp", "version": "1.0.0"},
            }
        )

    if method == "tools/list":
        return ok({"tools": MCP_TOOLS})

    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments", {})
        if name != "predict_emotions":
            return err(-32601, f"Unknown tool: {name}")
        text = args.get("text")
        texts = args.get("texts")
        if text is not None:
            batch = [text]
        elif texts:
            batch = list(texts)
        else:
            return err(-32602, "Provide either 'text' or 'texts'")
        results = predict_texts(batch)
        # MCP tool result: content[]
        content = []
        for r in results:
            content.append(
                {
                    "type": "text",
                    "text": json.dumps(r, ensure_ascii=False),
                }
            )
        return ok({"content": content, "isError": False})

    return err(-32601, f"Method not found: {method}")


# --- index.html ---
@app.get("/")
def index():
    return FileResponse(str(Path(__file__).parent / "static" / "index.html"))
