"""The same detector run with ONNX Runtime on a CPU (no PyTorch, no transformers): what the demo server uses.

Same windows (windowing.py) and same "highest window wins" rule as detector.py; only the engine differs.
The tokenizer is read straight from tokenizer.json with the small `tokenizers` library, and windows are scored two
at a time, so the server fits in 512 MB of memory.
"""
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from agentfw.windowing import windows


class Tok:
    """The two things windowing.py and the scorer need from a tokenizer."""

    def __init__(self, path):
        self.t = Tokenizer.from_file(str(path))
        self.t.no_truncation()  # tokenizer.json is saved with a 512-token cut; windowing.py does the splitting instead
        self.t.no_padding()
        self.cls_token_id, self.sep_token_id, self.pad_token_id = (self.t.token_to_id(s) for s in ("[CLS]", "[SEP]", "[PAD]"))

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.t.encode(text, add_special_tokens=add_special_tokens).ids}


class OnnxDetector:
    def __init__(self, model_dir, file="model_int8.onnx", batch=2):
        self.tok = Tok(f"{model_dir}/tokenizer.json")
        self.batch = batch
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.enable_cpu_mem_arena = False  # give memory back after each request
        self.session = ort.InferenceSession(f"{model_dir}/{file}", opts, providers=["CPUExecutionProvider"])

    def score(self, texts, batch=None):
        batch = batch or self.batch
        pieces, owner = [], []
        for i, t in enumerate(texts):
            for w in windows(self.tok, t):
                pieces.append([self.tok.cls_token_id] + w + [self.tok.sep_token_id])
                owner.append(i)
        best = [0.0] * len(texts)
        for s in range(0, len(pieces), batch):
            chunk = pieces[s:s + batch]
            n = max(map(len, chunk))
            ids = np.full((len(chunk), n), self.tok.pad_token_id, np.int64)
            mask = np.zeros((len(chunk), n), np.int64)
            for k, p in enumerate(chunk):
                ids[k, :len(p)], mask[k, :len(p)] = p, 1
            logits = self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
            e = np.exp(logits - logits.max(-1, keepdims=True))
            for k, p in enumerate((e[:, 1] / e.sum(-1)).tolist()):
                best[owner[s + k]] = max(best[owner[s + k]], p)
        return best
