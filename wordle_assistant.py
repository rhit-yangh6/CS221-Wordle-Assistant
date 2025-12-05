from __future__ import annotations
from assistant_context import AssistantContext, Agent
from wordle_core import History, WordLists, Belief, _vword, _as_feedback

class WordleAssistant:
    """Human-in-the-loop helper that works with ANY Agent."""
    def __init__(self, words: WordLists, agent: Agent, allow_probes: bool = True):
        self.words = words
        self.agent = agent
        self.allow_probes = allow_probes
        self.history: History = []
        self._rebuild_ctx()

    def set_agent(self, agent: Agent):
        self.agent = agent
        self._rebuild_ctx()

    def reset(self):
        self.history = []
        self._rebuild_ctx()

    def suggest(self) -> str:
        return self.agent.suggest(self._ctx)

    def observe(self, guess: str, feedback_like, reward=None, terminal=False):
        guess = _vword(guess)
        fb = _as_feedback(feedback_like)
        prev_ctx = self._ctx
        self.history.append((guess, fb))
        self._rebuild_ctx()
        self.agent.incorporate_feedback(prev_ctx, guess, fb, reward=reward, terminal=terminal)

    def status(self) -> dict:
        return {
            "tries": len(self.history),
            "remaining": len(self._ctx.candidates),
            "last": self.history[-1] if self.history else None,
            "some_candidates": self._ctx.candidates[:10]
        }

    def _rebuild_ctx(self):
        belief = Belief.from_full(self.words)
        belief.apply(self.history)
        cands = belief.candidates
        pool = self.words.all_words if (self.allow_probes or not cands) else cands
        self._ctx = AssistantContext(
            history=list(self.history),
            candidates=cands,
            pool=pool,
            words=self.words,
        )
