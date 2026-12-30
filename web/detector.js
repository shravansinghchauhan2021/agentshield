// The detector running in the visitor's browser: same tokenizer, same ONNX model, same 512-token windows and
// "highest window wins" rule as src/agentfw/onnx_detector.py. Nothing typed on the page is sent anywhere.
import { AutoTokenizer } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const REPO = "Shravan84/agentshield-detector";
const FILE = `https://huggingface.co/${REPO}/resolve/main/`;
const WINDOW = 512, STRIDE = 256, ROOM = WINDOW - 2;

export async function loadDetector(onProgress = () => {}) {
  const [tok, threshold] = await Promise.all([
    AutoTokenizer.from_pretrained(REPO),
    fetch(FILE + "threshold.json").then(r => r.json()).then(j => j["model_int8.onnx"]),
  ]);
  const model = await download(FILE + "model_int8.onnx", onProgress);
  const session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  const CLS = 1, SEP = 2;  // [CLS] and [SEP] in this tokenizer (same ids as the Python side)

  function windows(text) {  // same rule as windowing.py
    const ids = tok.encode(text, { add_special_tokens: false });
    if (ids.length <= ROOM) return [ids];
    const out = [];
    for (let s = 0; s <= ids.length - ROOM; s += STRIDE) out.push(ids.slice(s, s + ROOM));
    if ((ids.length - ROOM) % STRIDE) out.push(ids.slice(ids.length - ROOM));
    return out;
  }

  async function score(text) {
    let best = 0;
    const ws = windows(text);
    for (const w of ws) {  // one window at a time keeps memory low
      const ids = [CLS, ...w, SEP];
      const feeds = {
        input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]),
        attention_mask: new ort.Tensor("int64", new BigInt64Array(ids.length).fill(1n), [1, ids.length]),
      };
      const logits = (await session.run(feeds)).logits.data;
      const m = Math.max(logits[0], logits[1]);
      const p = Math.exp(logits[1] - m) / (Math.exp(logits[0] - m) + Math.exp(logits[1] - m));
      best = Math.max(best, p);
    }
    return { score: best, windows: ws.length };
  }
  return { score, threshold, tokenize: t => tok.encode(t, { add_special_tokens: false }) };
}

async function download(url, onProgress) {  // fetch with a progress callback; the browser caches the file
  const r = await fetch(url);
  const total = +r.headers.get("content-length") || 273e6;
  const reader = r.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(got / total);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  return buf;
}
