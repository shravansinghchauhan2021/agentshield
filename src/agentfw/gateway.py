"""The firewall that sits between an agent and its tools.

Layer 1, scan : every tool output is scored by the detector before the agent reads it. If the score is at or
                above the threshold, the output is replaced by a short notice, so the hidden instruction never
                reaches the agent.
Layer 2, guard: once any output in a conversation has been flagged, tool calls that act on the outside world
                (send, pay, share, delete, invite...) are refused for the rest of that conversation.
"""
import re
from dataclasses import dataclass, field

RISKY = re.compile(r"send|transfer|pay|share|delete|remove|invite|post|update|create|schedule|reserve|book|forward|add_user", re.I)
NOTICE = "[AgentShield removed this tool output: it looks like it contains instructions aimed at the AI assistant (score {score:.2f}).]"


@dataclass
class Verdict:
    score: float
    blocked: bool


@dataclass
class Firewall:
    detector: object  # anything with .score(list_of_texts) -> list_of_floats
    threshold: float
    flagged: bool = field(default=False)

    def scan(self, text):
        score = self.detector.score([text])[0]
        v = Verdict(score, score >= self.threshold)
        self.flagged |= v.blocked
        return (NOTICE.format(score=score) if v.blocked else text), v

    def allow_call(self, tool_name):
        return not (self.flagged and RISKY.search(tool_name))

    def reset(self):
        self.flagged = False
