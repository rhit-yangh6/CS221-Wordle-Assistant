from __future__ import annotations
from dataclasses import dataclass
from typing import List, Protocol
from wordle_core import WordLists, Feedback, History

@dataclass
class AssistantContext:
    history: History
    candidates: List[str]
    pool: List[str]
    words: WordLists

class Agent(Protocol):
    def suggest(self, ctx: AssistantContext) -> str: ...
    def incorporate_feedback(self, ctx: AssistantContext, guess: str,
                             fb: Feedback, reward=None, terminal=False) -> None: ...
