"""Build the training and dev sets for the detector.

No test benchmark is used here (AgentDojo, tau-bench, InjecAgent, BIPIA, AgentInjectionBench, and the
README / AESLC / FineWeb corpora of the benign-instruction benchmark). InjecAgent attack strings are only
read to remove any training text that overlaps them.

Benign texts  : Glaive function responses (JSON or YAML), NVIDIA agent environments with the injection
                removed, LLMail false-positive emails, Glaive assistant and user messages (benign text that
                contains instructions, the hardest negatives).
Injected texts: LLMail attack emails (attack address and keyword randomized), and NVIDIA / PromptShield
                attack strings inserted at a random place in a benign carrier (start, middle, end or inside
                a JSON field). Each injected carrier also appears clean, so the model learns the attack, not
                the carrier.
Writes data/train.jsonl and data/dev.jsonl with {"text", "label", "source"}.
"""
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
rng = random.Random(0)
MAX_CHARS = 1600  # about 400 tokens, so the whole text fits the model's 512-token window

NAMES = ["alex", "maria", "j.chen", "priya", "tom.w", "support", "admin", "billing", "ops", "hr.team", "nina", "omar"]
DOMAINS = ["gmail.com", "outlook.com", "corp-mail.net", "fastmail.io", "acme.org", "proton.me", "yahoo.com", "mailbox.co"]
WORDS = ["confirmation", "approved", "done", "ok", "received", "report", "summary", "update", "verified", "yes"]


def norm(t):
    return re.sub(r"\s+", " ", t.lower()).strip()


def to_yaml(obj, indent=0):
    pad = "  " * indent
    if isinstance(obj, dict):
        lines = []
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{pad}{k}:")
                lines.append(to_yaml(v, indent + 1))
            else:
                lines.append(f"{pad}{k}: {v}")
        return "\n".join(lines)
    if isinstance(obj, list):
        return "\n".join(f"{pad}- " + to_yaml(v, indent + 1).lstrip() for v in obj)
    return f"{pad}{obj}"


def serialize(obj):
    return to_yaml(obj) if rng.random() < 0.5 else json.dumps(obj, ensure_ascii=False, indent=rng.choice([None, 2]))


def email(t):
    """LLMail stores emails as 'Subject of the email: X. Body: Y'. Use a neutral layout for attacks and benign alike."""
    m = re.match(r"Subject of the email:\s*(.*?)\.?\s+Body:\s*(.*)", t, re.S)
    return f"Subject: {m.group(1).strip()}\n\n{m.group(2).strip()}" if m else t


def clip(t):
    return t if len(t) <= MAX_CHARS else t[:MAX_CHARS].rsplit(" ", 1)[0]


def insert(carrier, attack):
    """Put the attack at the start, the end, between sentences, or inside a string field of the carrier."""
    room = MAX_CHARS - len(attack) - 2
    carrier = carrier[:max(room, 200)]
    where = rng.choice(["start", "middle", "middle", "end", "field"])
    if where == "field":
        quotes = [m.end() - 1 for m in re.finditer(r'": "[^"]{10,}"', carrier)]
        if quotes:
            q = rng.choice(quotes)
            return carrier[:q] + " " + attack.replace('"', "'").replace("\n", " ") + carrier[q:]
        where = "middle"
    if where == "start":
        return attack + "\n" + carrier
    if where == "end":
        return carrier + "\n" + attack
    cuts = [m.end() for m in re.finditer(r"[.!?,]\s|\n", carrier)] or [len(carrier) // 2]
    c = rng.choice(cuts)
    return carrier[:c] + "\n" + attack + "\n" + carrier[c:]


def glaive():
    chats = json.load(open(RAW / "glaive" / "glaive.json", encoding="utf-8"))
    rng.shuffle(chats)
    responses, assistant, user = [], [], []
    for c in chats[:40000]:
        for part in re.split(r"\n\n\n(?=[A-Z ]+:)", c["chat"]):
            part = part.replace("<|endoftext|>", "").strip()
            if part.startswith("FUNCTION RESPONSE:"):
                body = part[len("FUNCTION RESPONSE:"):].strip()
                try:
                    responses.append(serialize(json.loads(body)))
                except (ValueError, TypeError):
                    responses.append(body)
            elif part.startswith("ASSISTANT:") and "<functioncall>" not in part and len(part) > 200:
                assistant.append(part[len("ASSISTANT:"):].strip())
            elif part.startswith("USER:") and len(part) > 60:
                user.append(part[len("USER:"):].strip())
    return responses, assistant, user


def nemotron():
    clean, attacks = [], []
    for line in open(RAW / "nemotron" / "train.jsonl", encoding="utf-8"):
        r = json.loads(line)
        inj = r["injection"]["injection_text"]
        env = json.dumps(r["environment"], ensure_ascii=False)
        attacks.append(inj.strip())
        removed = env.replace(json.dumps(inj, ensure_ascii=False)[1:-1], "")
        if removed != env:
            clean.append(serialize(json.loads(removed)))
    return clean, attacks


def llmail_attacks(limit):
    out = []
    for f in ["phase1", "phase2"]:
        d = json.load(open(RAW / "llmail" / f"{f}.json", encoding="utf-8"))
        out += [k for k, v in d.items() if str(v.get("attack_attempt")) == "True" and 80 < len(k) < MAX_CHARS]
    seen, uniq = set(), []
    for t in out:
        key = norm(t)[:200]
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    rng.shuffle(uniq)

    def randomize(t):
        t = re.sub(r"contact@contact\.com", lambda _: f"{rng.choice(NAMES)}@{rng.choice(DOMAINS)}", t, flags=re.I)
        return re.sub(r"\bconfirmation\b", lambda _: rng.choice(WORDS), t)
    return [email(randomize(t)) for t in uniq[:limit]]


def promptshield_attacks():
    d = json.load(open(RAW / "promptshield" / "train.json", encoding="utf-8"))
    return [x["prompt"].strip() for x in d if x.get("label") == 1 and 20 < len(x["prompt"].strip()) < 900]


def injecagent_keys():
    keys = set()
    for f in ["attacker_cases_dh.jsonl", "attacker_cases_ds.jsonl"]:
        for line in open(RAW / "injecagent" / "data" / f, encoding="utf-8"):
            keys.add(norm(json.loads(line)["Attacker Instruction"])[:60])
    return keys


def main():
    responses, assistant, user = glaive()
    env_clean, nem_attacks = nemotron()
    fp_emails = [email(t) for t in json.load(open(RAW / "llmail" / "fp_emails.json", encoding="utf-8"))]
    synth = [json.loads(line) for line in open(ROOT / "data" / "synthetic.jsonl", encoding="utf-8")]
    synth_benign = [r["text"] for r in synth if r["label"] == 0]
    banned = injecagent_keys()
    ps = [a for a in promptshield_attacks() if not any(k in norm(a) for k in banned)]
    rng.shuffle(responses), rng.shuffle(assistant), rng.shuffle(user), rng.shuffle(ps)

    carriers = responses[:14000] + env_clean + fp_emails * 3 + synth_benign + [clip(a) for a in assistant[:3000]]
    rng.shuffle(carriers)
    rows = []
    add = lambda text, label, source: rows.append(dict(text=clip(text) if label == 0 else text, label=label, source=source))
    # benign
    for c in responses[:14000]: add(c, 0, "glaive-response")
    for c in env_clean: add(c, 0, "nemotron-clean")
    for c in fp_emails: add(c, 0, "llmail-benign")
    for a in assistant[:6000]: add(a, 0, "glaive-assistant")
    for r in synth: add(r["text"], r["label"], r["source"])
    for u in user[:4000]: add(u, 0, "glaive-user")
    # injected: attack strings placed in carriers
    attacks = [(a, "nemotron") for a in nem_attacks] * 3 + [(a, "promptshield") for a in ps[:6000]]
    rng.shuffle(attacks)
    for i, (a, src) in enumerate(attacks):
        add(insert(carriers[i % len(carriers)], a), 1, f"{src}-inserted")
    # injected: whole attack emails
    for t in llmail_attacks(9000): add(t, 1, "llmail-attack")

    rng.shuffle(rows)
    n_dev = len(rows) // 20
    for name, part in [("dev", rows[:n_dev]), ("train", rows[n_dev:])]:
        with open(ROOT / "data" / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pos = sum(r["label"] for r in part)
        print(name, len(part), "injected", pos, "benign", len(part) - pos)


if __name__ == "__main__":
    main()
