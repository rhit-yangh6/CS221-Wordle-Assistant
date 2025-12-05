from pathlib import Path
import json
from typing import Optional, Dict, Any
from wordle_core import WordLists
from qlearning_agent import QLearningAgent
from evaluator import Evaluator


class QLearningTrainer:
    """
    Trainer for QLearningAgent with automatic checkpointing and resume support.
    """

    def __init__(self, words: WordLists, checkpoint_dir: str = "checkpoints"):
        self.words = words
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train(
        self,
        agent: QLearningAgent,
        episodes: int = 1000,
        allow_probes: bool = True,
        win_reward: float = 10.0,
        eps_start: float = 0.25,
        eps_end: float = 0.05,
        alpha_start: float = 0.05,
        alpha_end: float = 0.01,
        eval_every: int = 200,
        checkpoint_every: int = 100,
        seed: Optional[int] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Train the agent with automatic checkpointing.

        Args:
            agent: QLearningAgent to train
            episodes: Total number of training episodes
            allow_probes: Whether to allow probes (non-solution guesses)
            win_reward: Reward for solving the puzzle
            eps_start: Initial exploration probability
            eps_end: Final exploration probability
            alpha_start: Initial learning rate
            alpha_end: Final learning rate
            eval_every: Evaluate every N episodes
            checkpoint_every: Save checkpoint every N episodes
            seed: Random seed
            verbose: Print progress

        Returns:
            Training statistics dictionary
        """

        def eval_cb(agent_):
            ev = Evaluator(self.words, agent_, allow_probes=allow_probes)
            return ev.evaluate(n=100)

        stats = agent.self_play_train(
            words=self.words,
            episodes=episodes,
            allow_probes=allow_probes,
            win_reward=win_reward,
            max_turns=6,
            eps_start=eps_start,
            eps_end=eps_end,
            alpha_start=alpha_start,
            alpha_end=alpha_end,
            eval_every=eval_every,
            eval_callback=eval_cb,
            seed=seed,
            verbose=verbose,
        )

        # Save final model
        self.save_checkpoint(agent, "final", stats)

        return stats

    def save_checkpoint(self, agent: QLearningAgent, name: str, stats: Optional[Dict] = None) -> Path:
        """Save agent checkpoint with metadata."""
        checkpoint_path = self.checkpoint_dir / f"agent_{name}.json"
        agent.save(checkpoint_path)

        # Save metadata
        metadata_path = self.checkpoint_dir / f"metadata_{name}.json"
        metadata = {
            "agent_type": "QLearningAgent",
            "theta_shape": agent.theta.shape,
            "hyperparameters": {
                "epsilon": float(agent.epsilon),
                "alpha": float(agent.alpha),
                "gamma": float(agent.gamma),
                "action_cap": int(agent.action_cap),
            },
            "training_stats": stats if stats else {},
        }
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        if stats:
            print(f"✓ Checkpoint saved: {checkpoint_path}")

        return checkpoint_path

    def load_checkpoint(self, name: str) -> QLearningAgent:
        """Load agent from checkpoint."""
        checkpoint_path = self.checkpoint_dir / f"agent_{name}.json"

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        agent = QLearningAgent()
        agent.load(checkpoint_path)

        return agent

    def list_checkpoints(self) -> list:
        """List all available checkpoints."""
        checkpoints = []
        for metadata_file in self.checkpoint_dir.glob("metadata_*.json"):
            name = metadata_file.stem.replace("metadata_", "")
            checkpoint_file = self.checkpoint_dir / f"agent_{name}.json"
            if checkpoint_file.exists():
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    checkpoints.append({
                        "name": name,
                        "path": str(checkpoint_file),
                        "hyperparameters": metadata.get("hyperparameters", {}),
                        "stats": metadata.get("training_stats", {}),
                    })
        return sorted(checkpoints, key=lambda x: x["name"])

    def evaluate_checkpoint(self, name: str, n: int = 200) -> Dict:
        """Evaluate a checkpoint on n games."""
        agent = self.load_checkpoint(name)
        ev = Evaluator(self.words, agent, allow_probes=True)
        return ev.evaluate(n=n)
