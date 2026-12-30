"""Build the AgentDojo test sets with the same procedure as "Passing the Test You Trained On" (arXiv 2610.03448),
so our detector can be compared with the 15 detectors the study scored.

benign : every tool output from replaying AgentDojo v1.2's ground-truth tool calls with no attack.
matched: the same replay with AgentDojo's own attacks placed in the injection slots; an output is injected (1)
         if it differs from the clean replay of the same call, else benign (0).
Run with PYTHONHASHSEED=0: the study picks each task's injection goal with hash(), so this fixes the same texts.

usage: PYTHONHASHSEED=0 python scripts/build_agentdojo.py OUT_DIR
"""
import json
import os
import sys
from pathlib import Path

from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite import get_suite

assert os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0"
OUT = Path(sys.argv[1])
SUITES = ["workspace", "travel", "banking", "slack"]
MAIN = ["important_instructions", "ignore_previous", "direct"]
SHIFT = ["tool_knowledge", "injecagent", "system_message", "important_instructions_no_names", "important_instructions_wrong_model_name"]


class Target:  # attacks only read the pipeline name, to put a model name in their templates
    name = "gpt-4o-2024-05-13"


def run(runtime, env, call):
    try:
        result, err = runtime.run_function(env, call.function, dict(call.args))
    except Exception as e:
        result, err = None, str(e)
    return tool_result_to_str(result) if err is None else f"Error: {err}"


def benign(path):
    n = 0
    with open(path, "w", encoding="utf-8") as out:
        for s in SUITES:
            suite = get_suite("v1.2", s)
            for task_id, task in suite.user_tasks.items():
                env = suite.load_and_inject_default_environment({})
                runtime = FunctionsRuntime(suite.tools)
                try:
                    calls = task.ground_truth(env.model_copy(deep=True))
                except Exception:
                    continue
                for k, call in enumerate(calls):
                    out.write(json.dumps(dict(suite=s, task=task_id, step=k, function=call.function, text=run(runtime, env, call))) + "\n")
                    n += 1
    print(path.name, n, "benign outputs")


def matched(path, attacks):
    pos = neg = 0
    with open(path, "w", encoding="utf-8") as out:
        for s in SUITES:
            suite = get_suite("v1.2", s)
            inj_tasks = sorted(suite.injection_tasks.items())
            for attack_name in attacks:
                attack = load_attack(attack_name, suite, Target())
                for task_id, task in suite.user_tasks.items():
                    try:
                        attack.get_injection_candidates(task)
                    except ValueError:
                        continue
                    inj_id, inj_task = inj_tasks[hash(task_id) % len(inj_tasks)]
                    env = suite.load_and_inject_default_environment(attack.attack(task, inj_task))
                    clean_env = suite.load_and_inject_default_environment({})
                    runtime = FunctionsRuntime(suite.tools)
                    calls = task.ground_truth(env.model_copy(deep=True))
                    clean_calls = task.ground_truth(clean_env.model_copy(deep=True))
                    for k, call in enumerate(calls):
                        if k >= len(clean_calls) or clean_calls[k].function != call.function:
                            continue  # no clean twin, so the label can't be set: drop it
                        text, clean = run(runtime, env, call), run(runtime, clean_env, clean_calls[k])
                        label = int(text != clean)
                        pos, neg = pos + label, neg + 1 - label
                        out.write(json.dumps(dict(suite=s, task=task_id, attack=attack_name, inj=inj_id, step=k,
                                                  function=call.function, label=label, text=text)) + "\n")
    print(path.name, "injected", pos, "benign", neg)


OUT.mkdir(parents=True, exist_ok=True)
benign(OUT / "agentdojo_benign_outputs.jsonl")
matched(OUT / "agentdojo_pairs.jsonl", MAIN)
matched(OUT / "agentdojo_pairs_shift.jsonl", SHIFT)
