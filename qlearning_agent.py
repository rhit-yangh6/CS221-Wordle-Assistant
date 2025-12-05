from __future__ import annotations
from typing import Tuple, List, Optional
import random
import numpy as np
import json
from pathlib import Path

from assistant_context import Agent, AssistantContext
from wordle_core import Belief, feedback as fb_fn

def reward_from_feedback(
    fb, *,
    win_bonus: float = 10.0,
    base_step: float = -0.5,
    w_green: float = 1.0,
    w_yellow: float = 0.4,
    w_black: float = 0.0
) -> float:
    # Improved reward: penalize repeated letters and poor guesses more heavily.
    g = sum(1 for x in fb if x == 2)
    y = sum(1 for x in fb if x == 1)
    b = sum(1 for x in fb if x == 0)
    if g == 5:
        return win_bonus
    if b == 5:
        return base_step - 0.5
    return base_step + (w_green * g + w_yellow * y + w_black * b) / 5.0


FEATURE_DIM = 4

def _state_features_vec(ctx: AssistantContext) -> np.ndarray:
    """Return a 1D np.array of state features (just bias)."""
    return np.array([1.0], dtype=np.float32)

_alpha = ord('a')
def _letters_mask(words: List[str]) -> np.ndarray:
    """
    Binary mask of letters present per word (dedup per word):
      shape: (W, 26), 1 if letter present anywhere in the word, else 0
    """
    W = len(words)
    M = np.zeros((W, 26), dtype=np.float32)
    for i, w in enumerate(words):
        for ch in set(w):
            idx = ord(ch) - _alpha
            if 0 <= idx < 26:
                M[i, idx] = 1.0
    return M

def _coverage_scores(letter_freq_vec: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return (mask @ letter_freq_vec)

def _unique_counts(mask: np.ndarray) -> np.ndarray:
    return mask.sum(axis=1)

def _in_belief_flags(pool: List[str], belief_set: set) -> np.ndarray:
    return np.array([1.0 if w in belief_set else 0.0 for w in pool], dtype=np.float32)

def _letter_freq_vector(candidates: List[str]) -> np.ndarray:
    """Return 26-d frequency vector from candidates (not normalized)."""
    vec = np.zeros((26,), dtype=np.float32)
    if not candidates:
        return vec
    for w in candidates:
        for ch in w:
            idx = ord(ch) - _alpha
            if 0 <= idx < 26:
                vec[idx] += 1.0
    return vec


class QLearningAgent(Agent):

    def __init__(self, epsilon=0.15, alpha=0.1, gamma=0.99, action_cap: int = 1000):
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.action_cap = action_cap

        self.theta = np.array([
            0.0,   # bias
            1.0,   # unique_letters
            2.0,   # coverage (primary signal matching coverage heuristic)
            0.1,   # in_belief (weak preference for solution candidates)
        ], dtype=np.float32)


    def _score_actions_batch(self, ctx: AssistantContext, actions: List[str]) -> np.ndarray:
        """
        Compute Q(s,a) for a list of actions in one shot.
        """
        N = len(actions)

        cand = ctx.candidates
        if len(cand) > 2000:
            cand = random.sample(cand, 2000)
        letter_freq_vec = _letter_freq_vector(cand)

        mask = _letters_mask(actions)
        unique_letters = _unique_counts(mask)  # (N,)
        coverage_raw = _coverage_scores(letter_freq_vec, mask)  # (N,)
        denom = 5.0 * float(max(len(ctx.candidates), 1))
        coverage = coverage_raw / denom

        in_belief = _in_belief_flags(actions, belief_set=set(ctx.candidates))  # (N,)

        bias = np.ones((N,), dtype=np.float32)
        phi = np.stack([bias, unique_letters, coverage, in_belief], axis=1)  # (N,4)

        q = phi @ self.theta  # (N,)
        return q

    def _best_action(self, ctx: AssistantContext, actions: List[str]) -> Tuple[str, float]:
        """Return (best_action, best_q) from a list, batched."""
        if not actions:
            raise RuntimeError("No available actions.")
        q = self._score_actions_batch(ctx, actions)  # (N,)
        idx = int(np.argmax(q))
        return actions[idx], float(q[idx])


    def suggest(self, ctx: AssistantContext) -> str:
        # If only one candidate left, it must be the answer - suggest it!
        if len(ctx.candidates) == 1:
            return ctx.candidates[0]

        pool = self._prune_actions(ctx.pool, ctx)
        if not pool:
            raise RuntimeError("No available actions.")

        # ε-greedy with UCB-like exploration bonus
        if random.random() < self.epsilon:
            cand = ctx.candidates
            if len(cand) > 2000:
                cand = random.sample(cand, 2000)
            letter_freq_vec = _letter_freq_vector(cand)
            mask = _letters_mask(pool)
            unique_letters = _unique_counts(mask)
            coverage = _coverage_scores(letter_freq_vec, mask) / (5.0 * float(max(len(ctx.candidates), 1)))

            exploration_score = coverage + 0.5 * unique_letters
            idx = int(np.argmax(exploration_score))
            return pool[idx]

        a, _ = self._best_action(ctx, pool)
        return a

    def incorporate_feedback(self, ctx: AssistantContext, guess: str, fb, reward=None, terminal=False) -> None:
        r = float(reward if reward is not None else -1.0)

        q_sa, phi_sa = self._q_and_phi(ctx, guess)

        if terminal:
            target = r
        else:
            next_ctx = self._next_ctx_estimate(ctx, guess, fb)
            next_pool = self._prune_actions(next_ctx.pool, next_ctx)
            if next_pool:
                q_next = self._score_actions_batch(next_ctx, next_pool)
                target = r + self.gamma * float(np.max(q_next))
            else:
                target = r

        td = target - q_sa
        self.theta += self.alpha * td * phi_sa

    def _q_and_phi(self, ctx: AssistantContext, action: str) -> Tuple[float, np.ndarray]:
        """Compute Q(s,a) and feature vector for learning update."""
        cand = ctx.candidates
        if len(cand) > 2000:
            cand = random.sample(cand, 2000)
        letter_freq_vec = _letter_freq_vector(cand)
        mask = _letters_mask([action])
        unique_letters = float(_unique_counts(mask)[0])
        coverage = float((_coverage_scores(letter_freq_vec, mask)[0]) / (5.0 * max(len(ctx.candidates), 1)))
        in_belief = 1.0 if action in set(ctx.candidates) else 0.0

        phi = np.array([1.0, unique_letters, coverage, in_belief], dtype=np.float32)
        q = float(phi @ self.theta)
        return q, phi

    def _prune_actions(self, actions: List[str], ctx: AssistantContext) -> List[str]:
        """Top-K actions by Q-value to keep evaluation tractable."""
        if not actions:
            return actions
        if len(actions) <= self.action_cap:
            return actions

        # Score all actions and pick top-K
        q_scores = self._score_actions_batch(ctx, actions)
        order = np.argsort(-q_scores)
        K = min(self.action_cap, len(actions))
        return [actions[i] for i in order[:K]]

    def _next_ctx_estimate(self, ctx: AssistantContext, guess: str, fb) -> AssistantContext:
        """Simulate next context by filtering candidates consistent with (guess, fb)."""
        belief = Belief(candidates=list(ctx.candidates) if ctx.candidates else list(ctx.words.solutions))
        filtered = [w for w in belief.candidates if fb_fn(guess, w) == fb]
        belief.candidates = filtered
        pool = ctx.words.all_words
        return AssistantContext(
            history=ctx.history + [(guess, fb)],
            candidates=belief.candidates,
            pool=pool,
            words=ctx.words,
        )

    def _selfplay_episode(self, words, allow_probes: bool = True,
                          win_reward: float = 10.0,
                          max_turns: int = 6) -> dict:
        target = random.choice(words.solutions).lower()
        history = []
        tries = 0

        for _ in range(max_turns):
            tries += 1
            belief = Belief.from_full(words)
            belief.apply(history)
            pool = words.all_words if (allow_probes or not belief.candidates) else belief.candidates
            ctx = AssistantContext(
                history=list(history),
                candidates=list(belief.candidates),
                pool=list(pool),
                words=words,
            )

            guess = self.suggest(ctx)
            fb = fb_fn(guess, target)
            win = all(x == 2 for x in fb)
            reward = reward_from_feedback(fb, win_bonus=win_reward)
            terminal = win or tries >= max_turns

            self.incorporate_feedback(ctx, guess, fb, reward=reward, terminal=terminal)

            history.append((guess, fb))
            if terminal:
                return {"win": win, "tries": tries, "target": target}

        return {"win": False, "tries": max_turns, "target": target}

    def self_play_train(self,
                        words,
                        episodes: int = 5000,
                        allow_probes: bool = True,
                        win_reward: float = 10.0,
                        max_turns: int = 6,
                        eps_start: float = 0.30, eps_end: float = 0.05,
                        alpha_start: float = 0.10, alpha_end: float = 0.02,
                        seed: Optional[int] = None,
                        eval_every: int = 200,
                        eval_callback=None,
                        verbose: bool = True) -> dict:
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        wins = 0
        total_tries = 0
        stats = {"episodes": episodes, "checkpoints": []}

        def lerp(a, b, t): return a + (b - a) * t

        for ep in range(1, episodes + 1):
            t = (ep - 1) / max(1, episodes - 1)
            self.epsilon = lerp(eps_start, eps_end, t)
            self.alpha   = lerp(alpha_start, alpha_end, t)

            info = self._selfplay_episode(
                words,
                allow_probes=allow_probes,
                win_reward=win_reward,
                max_turns=max_turns,
            )
            wins += int(info["win"])
            total_tries += info["tries"]

            if verbose and (ep % max(1, episodes // 100) == 0 or ep == episodes):
                pct = int(ep * 100 / episodes)
                avg_win = wins / ep
                avg_tries = total_tries / ep
                print(f"\r[train sp] {pct}% ({ep}/{episodes})  ε={self.epsilon:.3f} α={self.alpha:.3f} "
                      f"win_rate={avg_win:.3f} avg_tries={avg_tries:.2f}", end="", flush=True)

            if eval_callback and eval_every and ep % eval_every == 0:
                if verbose: print()
                eval_stats = eval_callback(self)
                stats["checkpoints"].append({"episode": ep, "eval": eval_stats})
                if verbose:
                    print(f"[eval @ {ep}] {eval_stats}")

        if verbose:
            print()
        stats.update({
            "final_win_rate": wins / episodes if episodes else 0.0,
            "final_avg_tries": total_tries / episodes if episodes else 0.0,
            "epsilon": self.epsilon,
            "alpha": self.alpha,
        })
        return stats


    def train_from_data(self,
                        games: list,
                        words,
                        alpha_start: float = 0.10,
                        alpha_end: float = 0.02,
                        seed: Optional[int] = None,
                        verbose: bool = True) -> dict:
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        stats = {"games": len(games), "total_steps": 0}
        wins = 0

        for game_idx, game in enumerate(games):
            target = game["target"]
            steps = game["steps"]

            history = []
            for step_idx, (guess, fb_str) in enumerate(steps):
                # Convert feedback string to tuple of ints
                fb = tuple(int(c) for c in fb_str)

                # Build context
                belief = Belief.from_full(words)
                belief.apply(history)
                pool = words.all_words
                ctx = AssistantContext(
                    history=list(history),
                    candidates=list(belief.candidates),
                    pool=list(pool),
                    words=words,
                )

                win = all(x == 2 for x in fb)
                reward = reward_from_feedback(fb, win_bonus=10.0)
                terminal = win

                self.incorporate_feedback(ctx, guess, fb, reward=reward, terminal=terminal)

                history.append((guess, fb))
                stats["total_steps"] += 1

                if win:
                    wins += 1
                    break

            t = game_idx / max(1, len(games) - 1)
            self.alpha = alpha_start + (alpha_end - alpha_start) * t

            if verbose and (game_idx % max(1, len(games) // 100) == 0 or game_idx == len(games) - 1):
                pct = int((game_idx + 1) * 100 / len(games))
                win_rate = wins / (game_idx + 1)
                print(f"\r[train data] {pct}% ({game_idx+1}/{len(games)})  "
                      f"α={self.alpha:.3f}  win_rate={win_rate:.3f}", end="", flush=True)

        if verbose:
            print()

        stats.update({
            "final_win_rate": wins / len(games) if games else 0.0,
            "alpha": self.alpha,
        })
        return stats

    def save(self, filepath: str | Path) -> None:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "theta": self.theta.tolist(),
            "epsilon": float(self.epsilon),
            "alpha": float(self.alpha),
            "gamma": float(self.gamma),
            "action_cap": int(self.action_cap),
        }
        with open(filepath, 'w') as f:
            json.dump(checkpoint, f, indent=2)

    def load(self, filepath: str | Path) -> None:
        filepath = Path(filepath)
        with open(filepath, 'r') as f:
            checkpoint = json.load(f)

        self.theta = np.array(checkpoint["theta"], dtype=np.float32)
        self.epsilon = float(checkpoint["epsilon"])
        self.alpha = float(checkpoint["alpha"])
        self.gamma = float(checkpoint["gamma"])
        self.action_cap = int(checkpoint["action_cap"])
