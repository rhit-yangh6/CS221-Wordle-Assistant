from __future__ import annotations
import random
from typing import Dict, List, Optional

from assistant_context import Agent, AssistantContext
from wordle_core import WordLists, Belief, feedback, Feedback, History

class Evaluator:

    def __init__(self, words: WordLists, agent: Agent, allow_probes: bool = True):
        self.words = words
        self.agent = agent
        self.allow_probes = allow_probes

    def _build_ctx(self, history: History) -> AssistantContext:
        belief = Belief.from_full(self.words)
        belief.apply(history)
        cands = belief.candidates
        pool = self.words.all_words if (self.allow_probes or not cands) else cands
        return AssistantContext(history=history, candidates=cands, pool=pool, words=self.words)

    def run_episode(self, target_word: Optional[str] = None) -> Dict:
        target = (target_word or random.choice(self.words.solutions)).lower()
        history: History = []
        tries = 0

        for _ in range(6):
            tries += 1
            ctx = self._build_ctx(history)
            guess = self.agent.suggest(ctx)
            fb: Feedback = feedback(guess, target)
            win = all(x == 2 for x in fb)

            reward = 10.0 if win else -1.0
            terminal = win or tries >= 6

            if hasattr(self.agent, "incorporate_feedback"):
                self.agent.incorporate_feedback(ctx, guess, fb, reward=reward, terminal=terminal)

            history.append((guess, fb))
            if win:
                return {"win": True, "tries": tries, "target": target}

        return {"win": False, "tries": tries, "target": target}

    def evaluate(self, n: int = 200) -> Dict:
        wins = 0
        total_tries = 0
        guess_distribution = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
        won_tries = 0  # sum of tries for won games only

        for _ in range(n):
            info = self.run_episode()
            wins += int(info["win"])
            total_tries += info["tries"]

            if info["win"]:
                guess_distribution[info["tries"]] += 1
                won_tries += info["tries"]

        return {
            "wins": wins,
            "total": n,
            "win_rate": wins / n if n else 0.0,
            "avg_tries": total_tries / n if n else 0.0,
            "avg_tries_won": won_tries / wins if wins else 0.0,
            "guess_distribution": guess_distribution,
        }

    def evaluate_on_targets(self, targets: List[str]) -> Dict:
        wins = 0
        total_tries = 0
        guess_distribution = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
        won_tries = 0  # sum of tries for won games only

        for t in targets:
            info = self.run_episode(target_word=t)
            wins += int(info["win"])
            total_tries += info["tries"]

            if info["win"]:
                guess_distribution[info["tries"]] += 1
                won_tries += info["tries"]

        m = len(targets) or 1
        return {
            "wins": wins,
            "total": len(targets),
            "win_rate": wins / m,
            "avg_tries": total_tries / m,
            "avg_tries_won": won_tries / wins if wins else 0.0,
            "guess_distribution": guess_distribution,
        }
