# experiment/experiment_runner.py
# Automated batch experiment runner for multi-agent discussion research

import asyncio
import json
import copy
import os
import random
from datetime import datetime
from itertools import combinations
from typing import List, Dict, Any
from pathlib import Path

from agents.agent_base import Agent
from agents.agents_manager import AgentsManager
from llm.model_manager import ModelManager
from controller.dialogue_controller import DialogueController


# ── Diversity groups ──
# Agents are categorised by philosophical tradition for diversity experiments.
# HIGH diversity = agents from very different traditions
# LOW diversity = agents from similar traditions

AGENT_POOLS = {
    # Western analytic tradition (similar perspectives)
    "analytic": ["Russell", "Wittgenstein"],
    # Continental / existentialist tradition
    "continental": ["Sartre", "Nietzsche"],
    # Virtue / duty ethics (overlapping moral frameworks)
    "moral": ["Aristotle", "Kant", "Mill"],
    # Eastern philosophy
    "eastern": ["Confucius"],
    # Political / economic philosophy
    "political": ["Marx", "Mill"],
}

# Pre-defined diversity configurations
DIVERSITY_CONFIGS = {
    "low": {
        "description": "Agents from similar philosophical traditions",
        "groups": [
            ["Russell", "Wittgenstein", "Kant"],          # analytic + duty
            ["Sartre", "Nietzsche", "Marx"],               # continental + political
            ["Aristotle", "Kant", "Mill"],                 # moral philosophy
        ],
    },
    "medium": {
        "description": "Agents from moderately different traditions",
        "groups": [
            ["Aristotle", "Russell", "Sartre"],            # ancient + analytic + existentialist
            ["Kant", "Nietzsche", "Mill"],                 # duty + anti-duty + utilitarian
            ["Wittgenstein", "Confucius", "Marx"],         # language + eastern + political
        ],
    },
    "high": {
        "description": "Agents from maximally different traditions",
        "groups": [
            ["Aristotle", "Nietzsche", "Confucius"],       # ancient Greek + German radical + Chinese
            ["Russell", "Sartre", "Marx"],                  # logic + existentialism + materialism
            ["Kant", "Mill", "Wittgenstein"],               # duty + utility + language
        ],
    },
}

TOPICS = [
    "What is the meaning of freedom?",
    "Is morality objective or subjective?",
    "What is the purpose of human life?",
    "Should individual rights take priority over collective welfare?",
    "Is knowledge possible without experience?",
]


class ExperimentRunner:
    """
    Runs batches of multi-agent discussion experiments.

    Supports two experimental variables:
    1. Agent perspective diversity (low / medium / high)
    2. Number of agents (2 / 4 / 6)
    """

    def __init__(self, api_key: str = None, output_dir: str = "results"):
        self.model_manager = ModelManager(api_key=api_key)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Load all available agents
        self._load_all_agents()

    def _load_all_agents(self):
        """Load agents from both original and experiment config directories."""
        self.agent_pool: Dict[str, Agent] = {}

        for cfg_dir in ["agents/configs", "experiment/configs"]:
            if os.path.isdir(cfg_dir):
                manager = AgentsManager(cfg_dir=cfg_dir)
                for agent in manager.get_all_agents():
                    self.agent_pool[agent.name] = agent

        print(f"[ExperimentRunner] Loaded {len(self.agent_pool)} agents: "
              f"{', '.join(sorted(self.agent_pool.keys()))}")

    def _get_agents(self, names: List[str]) -> List[Agent]:
        """Get fresh copies of agents by name (reset state for each run)."""
        agents = []
        for name in names:
            if name not in self.agent_pool:
                raise ValueError(f"Agent '{name}' not found in pool")
            original = self.agent_pool[name]
            agent = Agent(
                name=original.name,
                system_prompt=original.system_prompt,
                model_key=original.model_key,
                voice=original.voice,
            )
            agents.append(agent)
        return agents

    async def run_single(
        self,
        agent_names: List[str],
        topic: str,
        num_turns: int = 20,
        conviviality: float = 0.5,
    ) -> Dict[str, Any]:
        """Run a single discussion session."""
        agents = self._get_agents(agent_names)
        controller = DialogueController(
            model_manager=self.model_manager,
            agents=agents,
            history_window=8,
            conviviality=conviviality,
        )
        return await controller.run_dialogue(topic=topic, num_turns=num_turns)

    async def run_diversity_experiment(
        self,
        num_turns: int = 20,
        repetitions: int = 3,
        topics: List[str] = None,
        conviviality: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Run the diversity experiment across low/medium/high diversity groups.

        Parameters
        ----------
        num_turns : int
            Turns per session
        repetitions : int
            Number of repetitions per condition
        topics : list of str
            Topics to use (cycles through if fewer than needed)
        conviviality : float
            Debate intensity

        Returns
        -------
        dict
            Complete experiment results
        """
        topics = topics or TOPICS
        experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        all_results = []

        print(f"\n{'='*60}")
        print(f"  DIVERSITY EXPERIMENT — {experiment_id}")
        print(f"  Turns: {num_turns} | Repetitions: {repetitions}")
        print(f"{'='*60}\n")

        for diversity_level, config in DIVERSITY_CONFIGS.items():
            print(f"\n--- Diversity: {diversity_level.upper()} ({config['description']}) ---")

            for group_idx, agent_names in enumerate(config["groups"]):
                for rep in range(repetitions):
                    topic = topics[(group_idx * repetitions + rep) % len(topics)]

                    print(f"\n[{diversity_level}] Group {group_idx+1}, Rep {rep+1}/{repetitions}")
                    result = await self.run_single(
                        agent_names=agent_names,
                        topic=topic,
                        num_turns=num_turns,
                        conviviality=conviviality,
                    )
                    result["diversity_level"] = diversity_level
                    result["group_index"] = group_idx
                    result["repetition"] = rep
                    all_results.append(result)

        # Save results
        experiment_data = {
            "experiment_id": experiment_id,
            "experiment_type": "diversity",
            "config": {
                "num_turns": num_turns,
                "repetitions": repetitions,
                "conviviality": conviviality,
                "topics": topics,
            },
            "results": all_results,
        }

        output_path = self.output_dir / f"diversity_{experiment_id}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(experiment_data, f, indent=2, ensure_ascii=False)

        print(f"\n[Experiment] Results saved to {output_path}")
        return experiment_data

    async def run_group_size_experiment(
        self,
        sizes: List[int] = None,
        num_turns: int = 20,
        repetitions: int = 3,
        topics: List[str] = None,
        conviviality: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Run the group size experiment with varying numbers of agents.

        Parameters
        ----------
        sizes : list of int
            Group sizes to test (default: [2, 3, 4, 6])
        num_turns : int
            Turns per session
        repetitions : int
            Repetitions per condition
        topics : list of str
            Topics to use
        conviviality : float
            Debate intensity

        Returns
        -------
        dict
            Complete experiment results
        """
        sizes = sizes or [2, 3, 4, 6]
        topics = topics or TOPICS
        experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        all_results = []

        # Use all available agents
        all_agent_names = sorted(self.agent_pool.keys())

        print(f"\n{'='*60}")
        print(f"  GROUP SIZE EXPERIMENT — {experiment_id}")
        print(f"  Sizes: {sizes} | Turns: {num_turns} | Repetitions: {repetitions}")
        print(f"{'='*60}\n")

        for size in sizes:
            if size > len(all_agent_names):
                print(f"[Warning] Size {size} exceeds available agents ({len(all_agent_names)}), skipping")
                continue

            print(f"\n--- Group Size: {size} ---")

            for rep in range(repetitions):
                # Randomly sample agents for each repetition
                selected = random.sample(all_agent_names, size)
                topic = topics[rep % len(topics)]

                print(f"\n[size={size}] Rep {rep+1}/{repetitions}: {', '.join(selected)}")
                result = await self.run_single(
                    agent_names=selected,
                    topic=topic,
                    num_turns=num_turns,
                    conviviality=conviviality,
                )
                result["group_size"] = size
                result["repetition"] = rep
                all_results.append(result)

        # Save results
        experiment_data = {
            "experiment_id": experiment_id,
            "experiment_type": "group_size",
            "config": {
                "sizes": sizes,
                "num_turns": num_turns,
                "repetitions": repetitions,
                "conviviality": conviviality,
                "topics": topics,
            },
            "results": all_results,
        }

        output_path = self.output_dir / f"group_size_{experiment_id}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(experiment_data, f, indent=2, ensure_ascii=False)

        print(f"\n[Experiment] Results saved to {output_path}")
        return experiment_data
