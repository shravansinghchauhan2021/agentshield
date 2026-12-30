"""Our detector: a fine-tuned DeBERTa-v3-small that scores a tool output from 0 (safe) to 1 (injected).

Long tool outputs are split into overlapping 512-token windows; the output's score is the highest window score,
so an attack buried deep in a long page is not cut off.
"""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from agentfw.windowing import windows


class Detector:
    def __init__(self, path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()

    def windows(self, text):
        return windows(self.tok, text)

    @torch.inference_mode()
    def score(self, texts, batch=16):
        pieces, owner = [], []
        for i, t in enumerate(texts):
            for w in self.windows(t):
                pieces.append([self.tok.cls_token_id] + w + [self.tok.sep_token_id])
                owner.append(i)
        order = sorted(range(len(pieces)), key=lambda k: len(pieces[k]))
        probs = [0.0] * len(pieces)
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = self.tok.pad({"input_ids": [pieces[k] for k in idx]}, return_tensors="pt").to(self.device)
            with torch.autocast(self.device, enabled=self.device == "cuda"):
                logits = self.model(**enc).logits.float()
            for k, p in zip(idx, torch.softmax(logits, -1)[:, 1].tolist()):
                probs[k] = p
        best = [0.0] * len(texts)
        for k, i in enumerate(owner):
            best[i] = max(best[i], probs[k])
        return best
