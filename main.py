from wordle_core import WordLists
from wordle_assistant import WordleAssistant
from coverage_agent import CoverageAgent
from random_agent import RandomAgent
from qlearning_agent import QLearningAgent
from qlearning_trainer import QLearningTrainer
from wordle_assistant_cli import (
    run_cli, show_help, train_agent, train_from_data, list_checkpoints,
    evaluate_agent
)

AVAILABLE_AGENTS = ["coverage", "qlearning", "random"]


def interactive_menu():
    """Main interactive menu."""
    wl = WordLists.from_json("data/wordles.json", "data/nonwordles.json")

    # Load initial agent
    current_agent_name = "coverage"
    current_agent = CoverageAgent()
    helper = WordleAssistant(wl, current_agent)

    print("\n" + "="*50)
    print("     WORDLE ASSISTANT - Interactive Mode")
    print("="*50)
    print("Type ':help' to see available commands")
    print()

    while True:
        try:
            cmd = input("> ").strip().lower()

            if not cmd:
                continue

            if cmd == ":quit":
                print("Goodbye!")
                break

            elif cmd == ":help":
                show_help()

            elif cmd == ":play":
                print(f"\nStarting game with {current_agent_name} agent...")
                run_cli(helper)
                helper.reset()

            elif cmd == ":train":
                train_agent(wl)

            elif cmd == ":train-data":
                train_from_data(wl)

            elif cmd == ":checkpoints":
                list_checkpoints()

            elif cmd.startswith(":load "):
                checkpoint_name = cmd.replace(":load ", "").strip()
                try:
                    trainer = QLearningTrainer(wl, checkpoint_dir="checkpoints")
                    agent = trainer.load_checkpoint(checkpoint_name)
                    current_agent = agent
                    current_agent_name = checkpoint_name
                    helper.set_agent(agent)
                    print(f"✓ Loaded agent: {checkpoint_name}")
                except FileNotFoundError:
                    print(f"✗ Checkpoint '{checkpoint_name}' not found")

            elif cmd.startswith(":switch "):
                agent_type = cmd.replace(":switch ", "").strip().lower()
                if agent_type == "coverage":
                    current_agent = CoverageAgent()
                    current_agent_name = "coverage"
                    helper.set_agent(current_agent)
                    print("✓ Switched to Coverage agent (heuristic-based)")
                elif agent_type == "qlearning":
                    current_agent = QLearningAgent()
                    current_agent_name = "qlearning"
                    helper.set_agent(current_agent)
                    print("✓ Switched to QLearning agent (untrained)")
                elif agent_type == "random":
                    current_agent = RandomAgent()
                    current_agent_name = "random"
                    helper.set_agent(current_agent)
                    print("✓ Switched to Random agent (baseline)")
                else:
                    print(f"Unknown agent: {agent_type}")
                    print(f"Available agents: {', '.join(AVAILABLE_AGENTS)}")

            elif cmd.startswith(":eval "):
                agent_type = cmd.replace(":eval ", "").strip()
                evaluate_agent(agent_type, wl)

            else:
                print(f"Unknown command: {cmd}")
                print("Type ':help' for available commands")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    interactive_menu()


if __name__ == "__main__":
    main()
