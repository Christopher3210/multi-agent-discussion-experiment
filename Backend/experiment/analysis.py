# experiment/analysis.py
# Statistical analysis and visualisation for experiment results

import json
import math
from pathlib import Path
from typing import Dict, List, Any
from collections import defaultdict

from .metrics import compute_all_metrics


def analyze_experiment(result_path: str) -> Dict[str, Any]:
    """
    Load experiment results, compute metrics, and produce analysis.

    Parameters
    ----------
    result_path : str
        Path to experiment JSON file

    Returns
    -------
    dict
        Analysis summary with per-condition statistics
    """
    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    experiment_type = data["experiment_type"]

    if experiment_type == "diversity":
        return _analyze_diversity(data)
    elif experiment_type == "group_size":
        return _analyze_group_size(data)
    else:
        raise ValueError(f"Unknown experiment type: {experiment_type}")


def _analyze_diversity(data: Dict) -> Dict[str, Any]:
    """Analyze diversity experiment results."""
    results_by_level = defaultdict(list)

    for session in data["results"]:
        level = session["diversity_level"]
        metrics = compute_all_metrics(session)
        metrics["session_id"] = session["session_id"]
        metrics["participants"] = session["participants"]
        results_by_level[level].append(metrics)

    summary = {}
    for level in ["low", "medium", "high"]:
        if level not in results_by_level:
            continue
        metrics_list = results_by_level[level]
        summary[level] = _aggregate_metrics(metrics_list)

    # Statistical comparisons
    comparisons = {}
    metric_keys = [
        "unique_claims", "type_token_ratio", "repetition_rate",
        "cross_reference_rate", "question_rate", "disagreement_rate",
        "speaker_balance", "claim_density",
    ]

    for key in metric_keys:
        comparisons[key] = {}
        for level in ["low", "medium", "high"]:
            if level in results_by_level:
                values = [m[key] for m in results_by_level[level] if key in m]
                comparisons[key][level] = {
                    "mean": _mean(values),
                    "std": _std(values),
                    "n": len(values),
                }

    analysis = {
        "experiment_type": "diversity",
        "experiment_id": data["experiment_id"],
        "per_condition": summary,
        "comparisons": comparisons,
    }

    # Save analysis
    out_path = Path(data["experiment_id"]).parent if "/" in data["experiment_id"] else Path("results")
    out_path = Path("results") / f"analysis_diversity_{data['experiment_id']}.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    _print_diversity_report(analysis)
    return analysis


def _analyze_group_size(data: Dict) -> Dict[str, Any]:
    """Analyze group size experiment results."""
    results_by_size = defaultdict(list)

    for session in data["results"]:
        size = session["group_size"]
        metrics = compute_all_metrics(session)
        metrics["session_id"] = session["session_id"]
        metrics["participants"] = session["participants"]
        results_by_size[size].append(metrics)

    summary = {}
    for size in sorted(results_by_size.keys()):
        summary[str(size)] = _aggregate_metrics(results_by_size[size])

    # Statistical comparisons
    comparisons = {}
    metric_keys = [
        "unique_claims", "type_token_ratio", "repetition_rate",
        "cross_reference_rate", "question_rate", "speaker_balance",
        "claim_density", "self_repetition_rate",
    ]

    for key in metric_keys:
        comparisons[key] = {}
        for size in sorted(results_by_size.keys()):
            values = [m[key] for m in results_by_size[size] if key in m]
            comparisons[key][str(size)] = {
                "mean": _mean(values),
                "std": _std(values),
                "n": len(values),
            }

    analysis = {
        "experiment_type": "group_size",
        "experiment_id": data["experiment_id"],
        "per_condition": summary,
        "comparisons": comparisons,
    }

    out_path = Path("results") / f"analysis_group_size_{data['experiment_id']}.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    _print_group_size_report(analysis)
    return analysis


def _aggregate_metrics(metrics_list: List[Dict]) -> Dict[str, Any]:
    """Compute mean and std for each numeric metric across runs."""
    if not metrics_list:
        return {}

    agg = {}
    numeric_keys = [
        k for k in metrics_list[0]
        if isinstance(metrics_list[0][k], (int, float))
    ]

    for key in numeric_keys:
        values = [m[key] for m in metrics_list if key in m]
        agg[key] = {
            "mean": _mean(values),
            "std": _std(values),
            "min": min(values) if values else 0,
            "max": max(values) if values else 0,
            "n": len(values),
        }

    return agg


def _mean(values: List[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def _std(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = sum(values) / len(values)
    variance = sum((x - m) ** 2 for x in values) / (len(values) - 1)
    return round(math.sqrt(variance), 4)


def _print_diversity_report(analysis: Dict):
    """Print a formatted report for diversity experiment."""
    print(f"\n{'='*70}")
    print(f"  DIVERSITY EXPERIMENT ANALYSIS")
    print(f"{'='*70}")

    comparisons = analysis["comparisons"]

    # Header
    levels = ["low", "medium", "high"]
    print(f"\n{'Metric':<25} {'Low':>15} {'Medium':>15} {'High':>15}")
    print("-" * 70)

    for metric, data in comparisons.items():
        row = f"{metric:<25}"
        for level in levels:
            if level in data:
                m = data[level]["mean"]
                s = data[level]["std"]
                row += f" {m:>8.3f}±{s:<5.3f}"
            else:
                row += f" {'N/A':>14}"
        print(row)

    print(f"\n{'='*70}\n")


def _print_group_size_report(analysis: Dict):
    """Print a formatted report for group size experiment."""
    print(f"\n{'='*70}")
    print(f"  GROUP SIZE EXPERIMENT ANALYSIS")
    print(f"{'='*70}")

    comparisons = analysis["comparisons"]
    sizes = sorted(analysis["per_condition"].keys(), key=int)

    # Header
    header = f"{'Metric':<25}"
    for size in sizes:
        header += f" {'n='+size:>14}"
    print(f"\n{header}")
    print("-" * (25 + 15 * len(sizes)))

    for metric, data in comparisons.items():
        row = f"{metric:<25}"
        for size in sizes:
            if size in data:
                m = data[size]["mean"]
                s = data[size]["std"]
                row += f" {m:>7.3f}±{s:<5.3f}"
            else:
                row += f" {'N/A':>14}"
        print(row)

    print(f"\n{'='*70}\n")
