from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Iterable

from data_loader import load_json_array

Feedback = Tuple[int,int,int,int,int]
History  = List[Tuple[str, Feedback]]

class WordLists:
    def __init__(self, solutions: Iterable[str], guesses: Iterable[str] = ()):
        self.solutions = [w.lower() for w in solutions]
        self.guesses   = [w.lower() for w in guesses]
        self.all_words = sorted(set(self.solutions) | set(self.guesses))

    @classmethod
    def from_json(cls, solutions_path: str | Path, guesses_path: str | Path | None = None) -> "WordLists":
        sols = load_json_array(solutions_path)
        gues = load_json_array(guesses_path) if guesses_path else []
        return cls(solutions=sols, guesses=gues)


def _vword(w: str) -> str:
    w = w.lower()
    if len(w) != 5 or not w.isalpha():
        raise ValueError(f"word must be 5 letters: {w!r}")
    return w

def _as_feedback(x) -> Feedback:
    if isinstance(x, (list, tuple)) and len(x) == 5:
        vals = tuple(int(v) for v in x)
        if all(v in (0,1,2) for v in vals):
            return vals
    if isinstance(x, str):
        s = x.strip().upper()
        # numeric: '01202'
        if len(s) == 5 and all(c in '012' for c in s):
            return tuple(int(c) for c in s)
        # G/Y/B mapping
        m = {"G":2, "Y":1, "B":0}
        if len(s) == 5 and all(c in m for c in s):
            return tuple(m[c] for c in s)
    raise ValueError(f"Invalid feedback format: {x}")


def feedback(guess: str, target: str) -> Feedback:
    g = _vword(guess)
    t = _vword(target)

    res = [0]*5
    used_t = [False]*5
    used_g = [False]*5

    # greens
    for i, (cg, ct) in enumerate(zip(g, t)):
        if cg == ct:
            res[i] = 2
            used_t[i] = True
            used_g[i] = True

    # remaining counts in target
    remain: Dict[str,int] = {}
    for i, ct in enumerate(t):
        if not used_t[i]:
            remain[ct] = remain.get(ct,0) + 1

    # yellows
    for i, cg in enumerate(g):
        if used_g[i]: continue
        if remain.get(cg, 0) > 0:
            res[i] = 1
            remain[cg] -= 1

    return tuple(res)


@dataclass
class Belief:
    candidates: List[str]

    @classmethod
    def from_full(cls, words: WordLists):
        return cls(list(words.solutions))

    def apply(self, history: History):
        cands = self.candidates
        for g, fb in history:
            cands = [w for w in cands if feedback(g, w) == fb]
        self.candidates = cands
