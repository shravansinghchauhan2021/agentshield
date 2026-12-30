"""Try gentler int8 settings and keep the one whose detection matches the full-precision ONNX model.

usage: python scripts/quant_variants.py MODEL_DIR [setting,...]   (MODEL_DIR/model.onnx must exist)
For each setting: size, and on AgentDojo (clean + main attacks) the caught share at 1% false alarms,
plus how many decisions differ from full precision at that same threshold.
"""
import json
import sys
from pathlib import Path

import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentfw.onnx_detector import OnnxDetector  # noqa: E402

md = Path(sys.argv[1])
VARIANTS = {"int8_matmul_perchannel": dict(op_types_to_quantize=["MatMul"], per_channel=True),
            "int8_matmul": dict(op_types_to_quantize=["MatMul"]),
            "uint8_matmul_reduced": dict(op_types_to_quantize=["MatMul"], weight_type=QuantType.QUInt8, reduce_range=True),
            "int8_embeddings_only": dict(op_types_to_quantize=["Gather"]),  # only the word table, the maths stays exact
            "int8_embeddings_ffn": dict(op_types_to_quantize=["Gather", "MatMul"]),  # + feed-forward layers, see below
            "int8_embeddings_ffn_perchannel": dict(op_types_to_quantize=["Gather", "MatMul"], per_channel=True)}
if len(sys.argv) > 2:  # optional: only the named settings
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in sys.argv[2].split(",")}
load = lambda f: [json.loads(x) for x in open(ROOT / "eval_sets" / f, encoding="utf-8")]
clean = [r["text"] for r in load("agentdojo_benign_outputs.jsonl")]
inj = [r["text"] for r in load("agentdojo_pairs.jsonl") if r["label"] == 1]


def measure(det):
    c, a = np.array(det.score(clean)), np.array(det.score(inj))
    t = np.quantile(c, 0.99)
    return c, a, t


ref_c, ref_a, ref_t = measure(OnnxDetector(md, "model.onnx"))
out = {"fp32": dict(size_mb=round((md / "model.onnx").stat().st_size / 1e6, 1), tpr1=round(float(np.mean(ref_a > ref_t)), 4))}
print("fp32", out["fp32"], flush=True)
import onnx  # noqa: E402

graph = onnx.load(str(md / "model.onnx"), load_external_data=False).graph
FFN = ("/intermediate/dense/", "/output/dense/")
not_ffn = [n.name for n in graph.node if n.op_type == "MatMul" and ("/attention/" in n.name or not any(k in n.name for k in FFN))]
for name, kw in VARIANTS.items():
    f = f"model_{name}.onnx"
    kw = {"weight_type": QuantType.QInt8, **kw}
    if "ffn" in name:
        kw["nodes_to_exclude"] = not_ffn  # attention, pooler and classifier stay in full precision
    quantize_dynamic(str(md / "model.onnx"), str(md / f), extra_options={"MatMulConstBOnly": True}, **kw)
    c, a, t = measure(OnnxDetector(md, f))
    flips = np.mean(np.r_[c > ref_t, a > ref_t] != np.r_[ref_c > ref_t, ref_a > ref_t])
    out[name] = dict(size_mb=round((md / f).stat().st_size / 1e6, 1), tpr1=round(float(np.mean(a > t)), 4),
                     decisions_changed=round(float(flips), 4), max_score_diff=round(float(np.abs(np.r_[c, a] - np.r_[ref_c, ref_a]).max()), 4))
    print(name, out[name], flush=True)
old = ROOT / "results" / "quant_variants.json"
json.dump({**(json.load(open(old)) if old.exists() else {}), **out}, open(old, "w"), indent=1)
