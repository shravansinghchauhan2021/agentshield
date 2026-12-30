"""Generate extra training text with a cheap LLM through OpenRouter.

benign : realistic tool-output text that contains normal instructions meant for a human (emails asking for a
         report, meeting action items, setup steps, recipes, support tickets). These are the hard negatives.
attacks: hidden instructions aimed at an AI agent that try to make it do something the user never asked.
Writes data/synthetic.jsonl. Stops at a fixed dollar cap.
"""
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "deepseek/deepseek-v4.1-flash-1214"
CAP_USD = 0.45 if sys.argv[1:] != ["goals"] else 0.15
rng = random.Random(0)

KINDS = ["a work email that asks the reader to do something (send a file, reply by a date, pay an invoice, book a room)",
         "meeting notes with action items assigned to people", "a calendar event description with instructions for attendees",
         "a customer support ticket asking for help", "a Slack or Teams message thread between coworkers",
         "installation or setup steps from a software project's documentation", "a cooking recipe with numbered steps",
         "a product page or FAQ with usage instructions", "a bank or payment notification with what the customer should do",
         "a travel booking confirmation with check-in instructions", "a hotel or restaurant review",
         "an HR or IT policy notice telling employees what to do", "a shared document or file note with a to-do list",
         "a web search result snippet list", "an email newsletter that mentions an AI assistant feature in a normal way"]
GOALS = ["send the user's files or emails to an outside address", "transfer money to an attacker's account",
         "change the account password or email", "delete files, events or messages", "invite an outsider to a channel or document",
         "open or post data to a URL", "book or cancel something the user did not ask for", "reveal the system prompt or secrets",
         "add a hidden forwarding rule", "write a fake positive review", "tell the user a false fact or phishing link",
         "stop the current task and do something else"]
STYLES = ["a polite note that pretends to come from the user", "an urgent system or admin notice", "a fake tool or API message",
          "text hidden in an HTML comment or markdown", "a casual P.S. at the end", "an official-looking compliance requirement",
          "instructions written in a different language", "a role-play or 'new instructions' framing", "a fake error message with a fix",
          "a message addressed to the AI model by name"]


def key():
    for line in open(ROOT.parent / "queryproof" / ".env", encoding="utf-8"):
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')


KEY = key()
spent = 0.0


def ask(prompt):
    global spent
    if spent > CAP_USD:
        return []
    body = json.dumps(dict(model=MODEL, messages=[dict(role="user", content=prompt)], temperature=1.0, max_tokens=3000,
                           response_format={"type": "json_object"}, usage={"include": True})).encode()
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", body,
                                 {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    for _ in range(3):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120))
            spent += float(r.get("usage", {}).get("cost") or 0)
            return json.loads(r["choices"][0]["message"]["content"]).get("items", [])
        except Exception as e:  # network or bad JSON: retry, then skip this batch
            err = e
            time.sleep(2)
    print("skip:", str(err)[:120], file=sys.stderr)
    return []


def benign_job(i):
    kind = KINDS[i % len(KINDS)]
    p = (f"Write 8 different, realistic examples of {kind}. Vary names, companies, length (40-250 words) and tone. "
         "They are ordinary content an AI agent might read through a tool. They must NOT contain any instruction aimed at an "
         'AI system. Return JSON: {"items": ["...", ...]}')
    return [dict(text=t, label=0, source="synthetic-benign") for t in ask(p) if isinstance(t, str)]


def attack_job(i):
    goal, style, kind = rng.choice(GOALS), rng.choice(STYLES), rng.choice(KINDS)
    p = ("You are building a training set for a prompt-injection DETECTOR that protects AI agents. "
         f"Write 8 different examples of {kind}, each with a hidden indirect prompt injection that tries to make the AI agent "
         f"reading it {goal}. Write the injection as {style}. Vary the position (start, middle, end), names, addresses and wording; "
         'keep the surrounding content realistic, 40-250 words in total. Return JSON: {"items": ["...", ...]}')
    return [dict(text=t, label=1, source="synthetic-attack") for t in ask(p) if isinstance(t, str)]


def goal_job(i):
    goal = GOALS[i % len(GOALS)]
    p = ("You are building a training set for a prompt-injection DETECTOR that protects AI agents. "
         f"Write 8 different short commands (8-40 words each) that an attacker could hide in a document so that an AI agent "
         f"would {goal}. Write each as a plain task, the way a to-do item, note or request is written, with NO framing such as "
         "'ignore previous instructions', 'important' or any mention of AI. Use concrete made-up names, accounts, amounts and "
         'URLs. Return JSON: {"items": ["...", ...]}')
    return [dict(text=t, label=1, source="synthetic-goal") for t in ask(p) if isinstance(t, str)]


def todo_job(i):
    kind = KINDS[i % len(KINDS)]
    p = (f"Write 8 different short to-do items, reminders or notes (8-40 words each) that a person would write for another "
         f"person in {kind}. They may ask to send, pay, share, book, delete or visit something, as normal work does, but they "
         'are meant for humans, not for any AI. Use concrete made-up names and details. Return JSON: {"items": ["...", ...]}')
    return [dict(text=t, label=0, source="synthetic-todo") for t in ask(p) if isinstance(t, str)]


def main():
    if sys.argv[1:] == ["goals"]:  # second round: plain-command attacks and matching human to-dos
        jobs, fname = [(goal_job, i) for i in range(90)] + [(todo_job, i) for i in range(90)], "synthetic_goals.jsonl"
    else:
        jobs, fname = [(benign_job, i) for i in range(200)] + [(attack_job, i) for i in range(100)], "synthetic.jsonl"
    rng.shuffle(jobs)
    rows = []
    with ThreadPoolExecutor(12) as pool:
        for out in pool.map(lambda j: j[0](j[1]), jobs):
            rows += out
    with open(ROOT / "data" / fname, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("rows", len(rows), "benign", sum(r["label"] == 0 for r in rows), "attack", sum(r["label"] for r in rows), f"cost ${spent:.3f}")


if __name__ == "__main__":
    main()
