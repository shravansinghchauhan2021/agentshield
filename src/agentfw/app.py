"""Demo server: paste a tool output, get the firewall's verdict.

  GET  /        the demo page (web/index.html)
  POST /scan    {"text": "..."} -> {"score": 0.97, "blocked": true, "threshold": 0.13, "agent_sees": "...", "ms": 41}
  GET  /health  "ok" once the model is loaded
  GET  /static/offline.json   the comparison table shown on the page (written by scripts/demo_table.py)

Settings (environment variables): MODEL_DIR (folder with the tokenizer and the ONNX file), ONNX_FILE, THRESHOLD.
THRESHOLD defaults to the value saved in MODEL_DIR/threshold.json: the score that flags 1% of clean AgentDojo outputs.
"""
import json
import os
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agentfw.gateway import Firewall
from agentfw.onnx_detector import OnnxDetector

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models" / "detector"))
ONNX_FILE = os.environ.get("ONNX_FILE", "model_int8.onnx")
saved = MODEL_DIR / "threshold.json"
if os.environ.get("THRESHOLD"):
    THRESHOLD = float(os.environ["THRESHOLD"])
else:
    THRESHOLD = json.load(open(saved))[ONNX_FILE] if saved.exists() else 0.5
MAX_CHARS = 20000  # longer texts are cut, so one request cannot keep the free server busy

detector = OnnxDetector(MODEL_DIR, ONNX_FILE)
app = FastAPI(title="AgentShield")
app.mount("/static", StaticFiles(directory=ROOT / "web" / "static"), name="static")


class ScanIn(BaseModel):
    text: str = Field(min_length=1)


@app.post("/scan")
def scan(req: ScanIn):
    start = time.perf_counter()
    fw = Firewall(detector, THRESHOLD)  # a new firewall per request: no state is shared between visitors
    agent_sees, v = fw.scan(req.text[:MAX_CHARS])
    return dict(score=round(v.score, 4), blocked=v.blocked, threshold=round(THRESHOLD, 4), agent_sees=agent_sees,
                ms=round(1000 * (time.perf_counter() - start)), cut=len(req.text) > MAX_CHARS)


@app.get("/health", response_class=PlainTextResponse)
def health():
    return "ok"


@app.get("/")
def page():
    return FileResponse(ROOT / "web" / "index.html")
