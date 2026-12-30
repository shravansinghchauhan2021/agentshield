"""The same detector run with ONNX Runtime on a CPU (no PyTorch needed): what the demo server uses.

Same windows (windowing.py) and same "highest window wins" rule as detector.py; only the engine differs.
"""
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from agentfw.windowing import windows


class OnnxDetector:
    def __init__(self, model_dir, file="model_int8.onnx"):
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(f"{model_dir}/{file}", opts, providers=["CPUExecutionProvider"])

    def score(self, texts, batch=8):
        pieces, owner = [], []
        for i, t in enumerate(texts):
            for w in windows(self.tok, t):
                pieces.append([self.tok.cls_token_id] + w + [self.tok.sep_token_id])
                owner.append(i)
        best = [0.0] * len(texts)
        for s in range(0, len(pieces), batch):
            chunk = pieces[s:s + batch]
            enc = self.tok.pad({"input_ids": chunk}, return_tensors="np")
            logits = self.session.run(None, {"input_ids": enc["input_ids"].astype(np.int64),
                                             "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
            e = np.exp(logits - logits.max(-1, keepdims=True))
            for k, p in enumerate((e[:, 1] / e.sum(-1)).tolist()):
                best[owner[s + k]] = max(best[owner[s + k]], p)
        return best
