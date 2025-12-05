from wordle_assistant import WordleAssistant
from wordle_core import _as_feedback, _vword, WordLists
from qlearning_agent import QLearningAgent
from qlearning_trainer import QLearningTrainer
from coverage_agent import CoverageAgent
from random_agent import RandomAgent
from evaluator import Evaluator


def show_help():
    """Display help message."""
    print("""
Available Commands:
  :play              Start/resume a Wordle game
  :train             Train Q-Learning agent with self-play
  :train-data        Train Q-Learning agent with generated data
  :checkpoints       List saved agent checkpoints
  :load <name>       Load a checkpoint to play with
  :switch <agent>    Switch agent: coverage, qlearning, or random
  :eval <agent>      Evaluate an agent on 200 games
  :help              Show this help message
  :quit              Exit the program

Available Agents:
  coverage           Heuristic-based (maximizes letter coverage)
  qlearning          Learned from self-play training
  random             Random selection (baseline)
""")


def train_agent(words: WordLists):
    """Interactive training mode."""
    print("\n=== Q-Learning Agent Training ===")
    trainer = QLearningTrainer(words, checkpoint_dir="checkpoints")

    # Show available checkpoints
    checkpoints = trainer.list_checkpoints()
    if checkpoints:
        print("\nExisting checkpoints:")
        for cp in checkpoints:
            stats = cp.get("stats", {})
            print(f"  - {cp['name']}: win_rate={stats.get('final_win_rate', 'N/A')}")

    # Ask if user wants to resume
    agent = QLearningAgent()
    if checkpoints:
        resume = input("\nResume from a checkpoint? (y/n): ").strip().lower()
        if resume == 'y':
            choice = input("Enter checkpoint name: ").strip()
            try:
                agent = trainer.load_checkpoint(choice)
                print(f"✓ Loaded checkpoint: {choice}")
            except FileNotFoundError:
                print("Checkpoint not found, starting fresh.")

    # Get training parameters
    print("\nTraining parameters (press Enter for defaults):")
    episodes = input("Episodes (default: 1000): ").strip()
    episodes = int(episodes) if episodes else 1000

    eps_start = input("Epsilon start (default: 0.25): ").strip()
    eps_start = float(eps_start) if eps_start else 0.25

    alpha_start = input("Alpha start (default: 0.05): ").strip()
    alpha_start = float(alpha_start) if alpha_start else 0.05

    eval_every = input("Evaluate every N episodes (default: 200): ").strip()
    eval_every = int(eval_every) if eval_every else 200

    checkpoint_every = input("Checkpoint every N episodes (default: 100): ").strip()
    checkpoint_every = int(checkpoint_every) if checkpoint_every else 100

    # Train
    print(f"\nStarting training for {episodes} episodes...")
    print("(This may take a few minutes)\n")

    stats = trainer.train(
        agent,
        episodes=episodes,
        allow_probes=True,
        win_reward=10.0,
        eps_start=eps_start,
        eps_end=0.05,
        alpha_start=alpha_start,
        alpha_end=0.01,
        eval_every=eval_every,
        checkpoint_every=checkpoint_every,
        verbose=True,
    )

    print(f"\nTraining complete!")
    print(f"Final win rate: {stats.get('final_win_rate', 'N/A'):.2%}")
    print(f"Final avg tries: {stats.get('final_avg_tries', 'N/A'):.2f}")
    print(f"Model saved to: checkpoints/agent_final.json")


def train_from_data(words: WordLists):
    """Train Q-Learning agent using pre-generated Wordle games."""
    import json

    print("\n=== Q-Learning Agent Training (From Generated Data) ===")

    # Load generated data
    data_path = "data/generated_wordle_training_1000.json"
    try:
        with open(data_path, 'r') as f:
            games = json.load(f)
        print(f"✓ Loaded {len(games)} games from {data_path}")
    except FileNotFoundError:
        print(f"✗ File not found: {data_path}")
        return
    except json.JSONDecodeError:
        print(f"✗ Invalid JSON in {data_path}")
        return

    trainer = QLearningTrainer(words, checkpoint_dir="checkpoints")

    # Show available checkpoints
    checkpoints = trainer.list_checkpoints()
    if checkpoints:
        print("\nExisting checkpoints:")
        for cp in checkpoints:
            stats = cp.get("stats", {})
            print(f"  - {cp['name']}: win_rate={stats.get('final_win_rate', 'N/A')}")

    # Ask if user wants to resume
    agent = QLearningAgent()
    if checkpoints:
        resume = input("\nResume from a checkpoint? (y/n): ").strip().lower()
        if resume == 'y':
            choice = input("Enter checkpoint name: ").strip()
            try:
                agent = trainer.load_checkpoint(choice)
                print(f"✓ Loaded checkpoint: {choice}")
            except FileNotFoundError:
                print("Checkpoint not found, starting fresh.")

    # Get training parameters
    print("\nTraining parameters (press Enter for defaults):")
    alpha_start = input("Alpha start (default: 0.10): ").strip()
    alpha_start = float(alpha_start) if alpha_start else 0.10

    alpha_end = input("Alpha end (default: 0.02): ").strip()
    alpha_end = float(alpha_end) if alpha_end else 0.02

    # Train
    print(f"\nStarting training on {len(games)} games...")
    print("(This should be faster than self-play)\n")

    stats = agent.train_from_data(
        games,
        words,
        alpha_start=alpha_start,
        alpha_end=alpha_end,
        verbose=True,
    )

    print(f"\nTraining complete!")
    print(f"Final win rate: {stats.get('final_win_rate', 'N/A'):.2%}")
    print(f"Total steps processed: {stats.get('total_steps', 'N/A')}")

    # Save checkpoint
    checkpoint_name = input("\nSave checkpoint as (e.g., 'data_trained'): ").strip()
    if checkpoint_name:
        trainer.save_checkpoint(agent, checkpoint_name, stats)
        print(f"✓ Checkpoint saved as '{checkpoint_name}'")


def list_checkpoints():
    """List available checkpoints."""
    trainer = QLearningTrainer(None, checkpoint_dir="checkpoints")
    checkpoints = trainer.list_checkpoints()

    if not checkpoints:
        print("No checkpoints found.")
        return

    print("\n=== Available Checkpoints ===")
    for cp in checkpoints:
        print(f"\nName: {cp['name']}")
        print(f"Path: {cp['path']}")
        hp = cp.get("hyperparameters", {})
        print(f"Hyperparameters: α={hp.get('alpha', 'N/A')}, ε={hp.get('epsilon', 'N/A')}")
        stats = cp.get("stats", {})
        if stats:
            print(f"Final Stats: win_rate={stats.get('final_win_rate', 'N/A'):.2%}, "
                  f"avg_tries={stats.get('final_avg_tries', 'N/A'):.2f}")


def evaluate_agent(agent_spec: str, words: WordLists):
    """
    Evaluate an agent by type or checkpoint.
    """
    print(f"Evaluating {agent_spec} on 200 games...")
    print("(This may take a minute)\n")

    agent = None
    agent_name = None

    # Check if it's a checkpoint specification (e.g., "qlearning:final")
    if ":" in agent_spec:
        agent_type, checkpoint = agent_spec.split(":", 1)
        if agent_type.lower() == "qlearning":
            try:
                agent = QLearningAgent()
                agent.load(f'checkpoints/agent_{checkpoint}.json')
                agent_name = f"QLearning Agent (trained: {checkpoint})"
            except FileNotFoundError:
                print(f"Checkpoint not found: {checkpoint}")
                print(f"Available checkpoints: (use :checkpoints to see)")
                return
        else:
            print(f"Only qlearning agents support checkpoints")
            return
    else:
        # Create the appropriate agent
        agent_type = agent_spec.lower()
        if agent_type == "coverage":
            agent = CoverageAgent()
            agent_name = "Coverage Agent (heuristic)"
        elif agent_type == "qlearning":
            agent = QLearningAgent()
            agent_name = "QLearning Agent (untrained)"
        elif agent_type == "random":
            agent = RandomAgent()
            agent_name = "Random Agent (baseline)"
        else:
            print(f"Unknown agent type: {agent_type}")
            print(f"Available: coverage, qlearning, random")
            print(f"Or use: qlearning:checkpoint_name (e.g., qlearning:final)")
            return

    # Evaluate
    ev = Evaluator(words, agent, allow_probes=True)
    result = ev.evaluate(n=200)

    print(f"\n=== Evaluation Results: {agent_name} ===")
    print(f"Win rate: {result['win_rate']:.2%} ({result['wins']}/{result['total']})")
    print(f"Avg tries (all games): {result['avg_tries']:.2f}")
    print(f"Avg tries (won only): {result['avg_tries_won']:.2f}")

    print(f"\nGuess Distribution:")
    dist = result['guess_distribution']
    for k in sorted(dist.keys()):
        count = dist[k]
        bar = '█' * count if count > 0 else ''
        pct = (count / result['wins'] * 100) if result['wins'] > 0 else 0
        print(f"  {k}/6: {count:3d} {bar:20s} ({pct:.1f}%)")


def run_cli(helper: WordleAssistant):
    print("\n=== Wordle Assistant (Human Mode) ===")
    print("Enter feedback as: 01202 or GYBBY\n")
    print("Commands: :quit, :reset")
    print("------------------------------------\n")

    helper.reset()

    for turn in range(1, 7):
        suggestion = helper.suggest()
        print(f"[Turn {turn}] Suggested guess → {suggestion.upper()}")

        # read user guess (could be different from the suggestion)
        while True:
            guess = input("Your guess (or press Enter to use suggestion): ").strip().lower()
            if guess == "":
                guess = suggestion
            if guess == ":quit":
                print("Goodbye.")
                return
            if guess == ":reset":
                print("Game reset.\n")
                helper.reset()
                break
            try:
                guess = _vword(guess)
                break
            except ValueError as e:
                print("Invalid guess:", e)

        # read user feedback
        while True:
            fb = input("Feedback (e.g. 01202 or GYBBY): ").strip()
            if fb == ":quit":
                print("Goodbye.")
                return
            if fb == ":reset":
                print("Game reset.\n")
                helper.reset()
                break
            try:
                fb_tuple = _as_feedback(fb)
                break
            except ValueError as e:
                print("Invalid feedback:", e)

        # if reset, restart turn loop
        if guess == ":reset" or fb == ":reset":
            continue

        # apply observation
        helper.observe(guess, fb_tuple)

        status = helper.status()
        print(f"Remaining candidates: {status['remaining']}")
        if status['some_candidates']:
            print("Top candidates:", status['some_candidates'])
        print()

        # win check (all greens)
        if all(x == 2 for x in fb_tuple):
            print("🎉 Word solved! Nice job!")
            return

    print("Reached 6 turns. Better luck tomorrow!")
