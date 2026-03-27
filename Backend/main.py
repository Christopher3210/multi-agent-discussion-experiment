# main.py
# Entry point for multi-agent discussion experiments

import asyncio
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Agent Discussion Experiment Runner"
    )
    parser.add_argument(
        "experiment",
        choices=["diversity", "group_size", "single", "analyze"],
        help="Type of experiment to run",
    )
    parser.add_argument("--turns", type=int, default=20, help="Turns per session")
    parser.add_argument("--reps", type=int, default=3, help="Repetitions per condition")
    parser.add_argument("--conviviality", type=float, default=0.5, help="Debate intensity (0-1)")
    parser.add_argument("--topic", type=str, default="What is the meaning of freedom?")
    parser.add_argument("--agents", type=str, nargs="+", help="Agent names for single run")
    parser.add_argument("--result-file", type=str, help="Result file for analysis")
    parser.add_argument("--api-key", type=str, help="OpenAI API key")

    args = parser.parse_args()

    # Set working directory to Backend/
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if args.experiment == "analyze":
        if not args.result_file:
            print("Error: --result-file required for analysis")
            sys.exit(1)
        from experiment.analysis import analyze_experiment
        from experiment.visualize import plot_diversity_comparison, plot_group_size_comparison, plot_speaker_distribution
        import json

        analysis = analyze_experiment(args.result_file)

        with open(args.result_file, "r") as f:
            data = json.load(f)

        if data["experiment_type"] == "diversity":
            plot_diversity_comparison(args.result_file)
        elif data["experiment_type"] == "group_size":
            plot_group_size_comparison(args.result_file)
            plot_speaker_distribution(args.result_file)

        print("\nAnalysis complete.")
        return

    # Run experiments
    from experiment.experiment_runner import ExperimentRunner

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: Set OPENAI_API_KEY env var or pass --api-key")
        sys.exit(1)

    runner = ExperimentRunner(api_key=api_key)

    if args.experiment == "single":
        agent_names = args.agents or ["Aristotle", "Russell", "Sartre", "Wittgenstein"]
        result = asyncio.run(
            runner.run_single(
                agent_names=agent_names,
                topic=args.topic,
                num_turns=args.turns,
                conviviality=args.conviviality,
            )
        )
        print(f"\nSession {result['session_id']} complete. {result['num_turns']} turns.")

    elif args.experiment == "diversity":
        asyncio.run(
            runner.run_diversity_experiment(
                num_turns=args.turns,
                repetitions=args.reps,
                conviviality=args.conviviality,
            )
        )

    elif args.experiment == "group_size":
        asyncio.run(
            runner.run_group_size_experiment(
                num_turns=args.turns,
                repetitions=args.reps,
                conviviality=args.conviviality,
            )
        )


if __name__ == "__main__":
    main()
