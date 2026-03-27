# experiment/visualize.py
# Generate charts and figures for experiment results

import json
from pathlib import Path
from typing import Dict, List
from collections import defaultdict

from .metrics import compute_all_metrics

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("[Warning] matplotlib not installed. Visualisations disabled.")


def plot_diversity_comparison(result_path: str, output_dir: str = "figures"):
    """Generate comparison charts for diversity experiment."""
    if not HAS_MATPLOTLIB:
        print("matplotlib required for visualisation")
        return

    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    out = Path(output_dir)
    out.mkdir(exist_ok=True)

    # Compute metrics per session
    results_by_level = defaultdict(list)
    for session in data["results"]:
        level = session["diversity_level"]
        metrics = compute_all_metrics(session)
        results_by_level[level].append(metrics)

    levels = ["low", "medium", "high"]
    colors = {"low": "#4CAF50", "medium": "#FF9800", "high": "#F44336"}

    # Key metrics to compare
    metric_configs = [
        ("unique_claims", "Unique Claims", "Count"),
        ("type_token_ratio", "Lexical Diversity (TTR)", "Ratio"),
        ("repetition_rate", "Repetition Rate", "Rate (lower is better)"),
        ("cross_reference_rate", "Cross-Reference Rate", "Rate"),
        ("claim_density", "Claim Density", "Claims per Turn"),
        ("disagreement_rate", "Disagreement Rate", "Rate"),
    ]

    # Bar charts for each metric
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, (key, title, ylabel) in enumerate(metric_configs):
        ax = axes[idx]
        means = []
        stds = []
        for level in levels:
            values = [m[key] for m in results_by_level.get(level, []) if key in m]
            means.append(sum(values) / len(values) if values else 0)
            stds.append(_std(values))

        bars = ax.bar(levels, means, yerr=stds, capsize=5,
                      color=[colors[l] for l in levels], alpha=0.8)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlabel("Diversity Level", fontsize=9)

        # Add value labels on bars
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{mean:.3f}', ha='center', va='bottom', fontsize=8)

    plt.suptitle("Effect of Agent Perspective Diversity on Discussion Quality",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out / "diversity_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Visualise] Saved: {out / 'diversity_comparison.png'}")


def plot_group_size_comparison(result_path: str, output_dir: str = "figures"):
    """Generate comparison charts for group size experiment."""
    if not HAS_MATPLOTLIB:
        print("matplotlib required for visualisation")
        return

    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    out = Path(output_dir)
    out.mkdir(exist_ok=True)

    results_by_size = defaultdict(list)
    for session in data["results"]:
        size = session["group_size"]
        metrics = compute_all_metrics(session)
        results_by_size[size].append(metrics)

    sizes = sorted(results_by_size.keys())
    size_labels = [str(s) for s in sizes]

    metric_configs = [
        ("unique_claims", "Unique Claims", "Count"),
        ("type_token_ratio", "Lexical Diversity (TTR)", "Ratio"),
        ("repetition_rate", "Repetition Rate", "Rate (lower is better)"),
        ("self_repetition_rate", "Self-Repetition Rate", "Rate (lower is better)"),
        ("speaker_balance", "Speaker Balance", "Balance (1.0 = perfectly even)"),
        ("claim_density", "Claim Density", "Claims per Turn"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, (key, title, ylabel) in enumerate(metric_configs):
        ax = axes[idx]
        means = []
        stds = []
        for size in sizes:
            values = [m[key] for m in results_by_size[size] if key in m]
            means.append(sum(values) / len(values) if values else 0)
            stds.append(_std(values))

        ax.errorbar(sizes, means, yerr=stds, marker='o', capsize=5,
                    linewidth=2, markersize=8, color='#2196F3')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlabel("Number of Agents", fontsize=9)
        ax.set_xticks(sizes)

    plt.suptitle("Effect of Group Size on Multi-Agent Discussion Quality",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out / "group_size_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Visualise] Saved: {out / 'group_size_comparison.png'}")


def plot_speaker_distribution(result_path: str, output_dir: str = "figures"):
    """Plot speaker distribution across conditions."""
    if not HAS_MATPLOTLIB:
        return

    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    out = Path(output_dir)
    out.mkdir(exist_ok=True)

    # Show one example from each condition
    if data["experiment_type"] == "group_size":
        sizes = sorted(set(s["group_size"] for s in data["results"]))
        fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4))
        if len(sizes) == 1:
            axes = [axes]

        for idx, size in enumerate(sizes):
            sessions = [s for s in data["results"] if s["group_size"] == size]
            if not sessions:
                continue
            session = sessions[0]  # First session as example
            speakers = [u["speaker"] for u in session["utterances"]]
            counts = {}
            for name in session["participants"]:
                counts[name] = speakers.count(name)

            axes[idx].bar(counts.keys(), counts.values(), color='#42A5F5', alpha=0.8)
            axes[idx].set_title(f"n={size}", fontsize=11, fontweight='bold')
            axes[idx].set_ylabel("Utterances")
            axes[idx].tick_params(axis='x', rotation=45)

        plt.suptitle("Speaker Distribution by Group Size", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(out / "speaker_distribution.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[Visualise] Saved: {out / 'speaker_distribution.png'}")


def _std(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = sum(values) / len(values)
    variance = sum((x - m) ** 2 for x in values) / (len(values) - 1)
    return variance ** 0.5
