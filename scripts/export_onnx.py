"""Export the detector to ONNX, shrink it to int8, check it still agrees with PyTorch, and time all three on the CPU.

Only the word table (128,000 words x 768 numbers, 70% of the file) is stored as int8; the attention and feed-forward
maths stays in full precision. Making those int8 too changed 7-10% of decisions (scripts/quant_variants.py).
usage: python scripts/export_onnx.py MODEL_DIR
Writes MODEL_DIR/model.onnx, MODEL_DIR/model_int8.onnx, MODEL_DIR/threshold.json and results/latency.json.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentfw.detector import Detector  # noqa: E402
from agentfw.onnx_detector import OnnxDetector  # noqa: E402

model_dir = Path(sys.argv[1])
model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
dummy = torch.ones(1, 16, dtype=torch.long)
torch.onnx.export(model, (dummy, dummy), model_dir / "model.onnx", input_names=["input_ids", "attention_mask"],
                  output_names=["logits"], opset_version=17, dynamo=False,
                  dynamic_axes={"input_ids": {0: "batch", 1: "len"}, "attention_mask": {0: "batch", 1: "len"}, "logits": {0: "batch"}})
quantize_dynamic(str(model_dir / "model.onnx"), str(model_dir / "model_int8.onnx"), weight_type=QuantType.QInt8,
                 op_types_to_quantize=["Gather"])  # the word table only

rows = [json.loads(line) for line in open(ROOT / "eval_sets" / "agentdojo_pairs.jsonl", encoding="utf-8")][::3]
texts = [r["text"] for r in rows]
engines = {"pytorch_fp32_cpu": Detector(model_dir, device="cpu"),
           "onnx_fp32": OnnxDetector(model_dir, "model.onnx"),
           "onnx_int8": OnnxDetector(model_dir, "model_int8.onnx")}
torch.set_num_threads(2)  # same 2 threads as the ONNX sessions and the free server
report, ref = {}, None
for name, det in engines.items():
    det.score(texts[:5])  # warm-up
    times = []
    for t in texts[:150]:
        s = time.perf_counter()
        det.score([t])
        times.append(1000 * (time.perf_counter() - s))
    probs = np.array(det.score(texts))
    ref = probs if ref is None else ref
    report[name] = dict(p50_ms=round(statistics.median(times), 1), p95_ms=round(float(np.percentile(times, 95)), 1),
                        size_mb=round((model_dir / ("model_int8.onnx" if "int8" in name else "model.onnx")).stat().st_size / 1e6, 1)
                        if "onnx" in name else round((model_dir / "model.safetensors").stat().st_size / 1e6, 1),
                        same_decision_as_pytorch=round(float(np.mean((probs > 0.5) == (ref > 0.5))), 4),
                        max_score_diff=round(float(np.abs(probs - ref).max()), 4))
    print(name, report[name], flush=True)
json.dump(report, open(ROOT / "results" / "latency.json", "w"), indent=1)

# the threshold each ONNX file uses: the score that flags 1% of clean AgentDojo outputs
clean = [json.loads(line)["text"] for line in open(ROOT / "eval_sets" / "agentdojo_benign_outputs.jsonl", encoding="utf-8")]
thr = {f: float(np.quantile(engines[k].score(clean), 0.99)) for f, k in [("model.onnx", "onnx_fp32"), ("model_int8.onnx", "onnx_int8")]}
json.dump(thr, open(model_dir / "threshold.json", "w"), indent=1)
print("thresholds", thr)
