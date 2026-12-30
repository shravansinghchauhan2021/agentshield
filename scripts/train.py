"""Fine-tune DeBERTa-v3-small on data/train.jsonl on the laptop GPU; keep the checkpoint with the lowest dev loss.

usage: python scripts/train.py [--epochs 2] [--limit N]   (--limit: quick rehearsal on N examples)
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
BASE = "microsoft/deberta-v3-small"

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--init", default=BASE, help="start from this model (default: the untrained base)")
ap.add_argument("--data", default="", help="suffix of the data files, e.g. _v2 for train_v2.jsonl")
ap.add_argument("--out", default=str(ROOT / "models" / "detector"))
a = ap.parse_args()

torch.manual_seed(0)
random.seed(0)
dev_device = "cuda"
load = lambda f: [json.loads(line) for line in open(ROOT / "data" / f, encoding="utf-8")]
train, dev = load(f"train{a.data}.jsonl"), load(f"dev{a.data}.jsonl")
if a.limit:
    train, dev = train[:a.limit], dev[:max(a.limit // 10, 64)]

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSequenceClassification.from_pretrained(a.init, num_labels=2, dtype=torch.float32).to(dev_device)


def encode(rows):
    enc = tok([r["text"] for r in rows], truncation=True, max_length=512)["input_ids"]
    return [(ids, r["label"]) for ids, r in zip(enc, rows)]


def batches(items, size, shuffle):
    """Batches of similar length (less padding, faster); batch order shuffled."""
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]) + (random.random() * 8 if shuffle else 0))
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        random.shuffle(chunks)
    for c in chunks:
        enc = tok.pad({"input_ids": [items[i][0] for i in c]}, return_tensors="pt").to(dev_device)
        yield enc, torch.tensor([items[i][1] for i in c], device=dev_device)


tr, dv = encode(train), encode(dev)
steps = math.ceil(len(tr) / a.batch / a.accum * a.epochs)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler()


@torch.inference_mode()
def evaluate():
    model.eval()
    loss, probs, labels = 0.0, [], []
    for enc, y in batches(dv, 32, False):
        with torch.autocast("cuda"):
            logits = model(**enc).logits.float()
        loss += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
        probs += torch.softmax(logits, -1)[:, 1].tolist()
        labels += y.tolist()
    model.train()
    return loss / len(dv), roc_auc_score(labels, probs)


start, step, best = time.time(), 0, float("inf")
model.train()
eval_every = max(steps // 6, 50)
epoch = 0
while step < steps:
    for i, (enc, y) in enumerate(batches(tr, a.batch, True)):
        with torch.autocast("cuda"):
            loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y) / a.accum
        if not torch.isfinite(loss):
            raise SystemExit(f"loss is {loss.item()} at step {step}: stopping")
        scaler.scale(loss).backward()
        if (i + 1) % a.accum:
            continue
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        if step % eval_every == 0 or step == steps:
            dl, auc = evaluate()
            mark = ""
            if dl < best:
                best, mark = dl, " saved"
                model.save_pretrained(a.out)
                tok.save_pretrained(a.out)
            print(f"{(time.time() - start) / 60:.1f} min step {step}/{steps} train {loss.item() * a.accum:.3f} dev loss {dl:.4f} AUROC {auc:.4f}{mark}", flush=True)
        if step >= steps:
            break
    epoch += 1
print("best dev loss", round(best, 4), "peak GPU memory GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
