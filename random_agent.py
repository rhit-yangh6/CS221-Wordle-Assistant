import random
from assistant_context import AssistantContext

class RandomAgent:
    def suggest(self, ctx: AssistantContext) -> str:
        return random.choice(ctx.pool)

    def incorporate_feedback(self, ctx: AssistantContext, guess, fb, reward=None, terminal=False):
        pass
