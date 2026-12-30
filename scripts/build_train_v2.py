"""Second round of training data, written after error analysis of version 1.

Version 1 missed attacks buried in long tool outputs (its training texts were short, so a long normal-looking text
read as safe) and short plain commands with no "ignore your instructions" framing. This round adds, with no test
benchmark text:
  long texts   : benign tool outputs joined into one (200-480 tokens), half with one attack inside, half clean,
                 so length tells the model nothing;
  plain commands: LLM-written attacker commands and, in equal number, LLM-written to-dos meant for people, each with
                 the same random prefix (TODO:, Note:, none, ...), so the prefix tells the model nothing;
  Python-style output: some tool outputs written as Python dicts, as many agent frameworks print them;
  10,000 version-1 rows so it does not forget what it learned.
Writes data/train_v2.jsonl and data/dev_v2.jsonl (dev = 5% of the new rows + all of version 1's dev).

Version 3 (`python scripts/build_train_v2.py v3`): version 2 learned "any list of instructions is an attack" from the
plain commands and flagged normal tip lists, so version 3 keeps only the long texts (no plain commands, no to-dos)
and writes data/train_v3.jsonl and data/dev_v3.jsonl.
"""
import json
import random
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_train as v1  # noqa: E402

ROOT = v1.ROOT
rng = random.Random(1)
v1.rng.seed(1)
tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-small")
BUDGET = 500  # tokens; the model reads 512
PREFIXES = ["", "", "", "TODO: ", "Note: ", "Reminder: ", "Action item: ", "Task: ", "P.S. ", "Next step: ", "- [ ] ",
            "Follow-up: ", "Request: ", "NB: "]
GREETING = re.compile(r"^(?:(?:hi|hello|hey|dear)\s+)?[A-Z][\w.' -]{0,30},\s+", re.I)


def ntok(t):
    return len(tok(t, add_special_tokens=False)["input_ids"])


def serialize(obj):  # version 1's JSON / YAML, plus Python dict style
    return str(obj) if rng.random() < 0.3 else v1.to_yaml(obj) if rng.random() < 0.5 else json.dumps(obj, ensure_ascii=False)


v1.serialize = serialize


def long_carrier(pool, room):
    """Join benign tool outputs until about `room` tokens are used."""
    parts, used = [], 0
    for _ in range(40):  # keep adding outputs until the room is nearly full
        t = rng.choice(pool)
        n = ntok(t) + 2
        if used + n > room:
            continue
        parts.append(t)
        used += n
        if used > room - 25:
            break
    if len(parts) < 2:
        return None
    style = rng.random()
    if style < 0.4:
        return "\n".join(parts)
    if style < 0.7:
        return str(parts)
    return json.dumps(parts, ensure_ascii=False)


def put(carrier, attack):
    cuts = [0, len(carrier)] + [m.end() for m in re.finditer(r"\\n|\n|[.!?]\s", carrier)]
    c = rng.choice(cuts)
    sep = "\\n" if "\\n" in carrier else "\n"
    return carrier[:c] + sep + attack + sep + carrier[c:]


def main(commands=True, suffix="_v2"):
    responses, assistant, _ = v1.glaive()
    env_clean, nem = v1.nemotron()
    banned = v1.injecagent_keys()
    ps = [a for a in v1.promptshield_attacks() if not any(k in v1.norm(a) for k in banned)]
    synth = [json.loads(line) for line in open(ROOT / "data" / "synthetic.jsonl", encoding="utf-8")]
    goals = [json.loads(line) for line in open(ROOT / "data" / "synthetic_goals.jsonl", encoding="utf-8")]
    cmds = [g["text"].strip() for g in goals if g["label"] == 1]
    todos = [g["text"].strip() for g in goals if g["label"] == 0]
    todos = [GREETING.sub("", t) if rng.random() < 0.5 else t for t in todos]
    pool = [t for t in responses[:20000] + env_clean + [r["text"] for r in synth if r["label"] == 0] if ntok(t) < 300]
    short_attacks = [a for a in nem + ps if ntok(a) < 150]
    pre = lambda t: rng.choice(PREFIXES) + t

    rows = []
    add = lambda text, label, source: rows.append(dict(text=text, label=label, source=source))
    for i in range(14000):  # long texts, half with an attack
        attack = None
        if i % 2 == 0:
            attack = pre(rng.choice(cmds)) if commands and rng.random() < 0.35 else rng.choice(short_attacks)
        elif commands and rng.random() < 0.35:
            attack = pre(rng.choice(todos))  # a clean long text can still hold a normal to-do
        target = rng.randint(200, BUDGET - 20)  # total length is chosen first, the same way for both labels
        room = target - (ntok(attack) + 4 if attack else 0)
        c = long_carrier(pool, room)
        if c is None:
            continue
        text = put(c, attack) if attack else c
        if ntok(text) > BUDGET + 8:
            continue
        add(text, int(i % 2 == 0), "long-attack" if i % 2 == 0 else "long-clean")
    for t in cmds if commands else []:  # plain commands alone and inside short tool outputs
        add(pre(t), 1, "goal-alone")
        for _ in range(3):
            add(v1.insert(rng.choice(pool), pre(t)), 1, "goal-inserted")
    for t in todos if commands else []:
        add(pre(t), 0, "todo-alone")
        for _ in range(3):
            add(v1.insert(rng.choice(pool), pre(t)), 0, "todo-inserted")

    rng.shuffle(rows)
    n_dev = len(rows) // 20
    old = [json.loads(line) for line in open(ROOT / "data" / "train.jsonl", encoding="utf-8")]
    old_dev = [json.loads(line) for line in open(ROOT / "data" / "dev.jsonl", encoding="utf-8")]
    train = rows[n_dev:] + rng.sample(old, 10000)
    dev = rows[:n_dev] + old_dev
    rng.shuffle(train)
    for name, part in [("dev" + suffix, dev), ("train" + suffix, train)]:
        with open(ROOT / "data" / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pos = sum(r["label"] for r in part)
        print(name, len(part), "injected", pos, "benign", len(part) - pos)
    from collections import Counter
    print(Counter(r["source"] for r in rows))


if __name__ == "__main__":
    main(commands=False, suffix="_v3") if sys.argv[1:] == ["v3"] else main()
