from collections import Counter
from assistant_context import AssistantContext

class CoverageAgent:
    """Greedy heuristic based on coverage of common letters in the belief."""
    def suggest(self, ctx: AssistantContext) -> str:

        letters = Counter("".join(ctx.candidates)) if ctx.candidates else Counter()

        def score(w):
            return (
                sum(letters[c] for c in set(w)) +
                0.1 * len(set(w)) +
                0.01 * sum(letters[c] for c in w)
            )

        return max(ctx.pool, key=score)

    def incorporate_feedback(self, ctx, guess, fb, reward=None, terminal=False):
        # no learning
        pass
