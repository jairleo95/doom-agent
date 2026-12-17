import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

def load_metrics(path):
    metrics_file = Path(path) / "metrics.json"
    if not metrics_file.exists():
        # Try finding it in a subfolder (sometimes hydra adds a timestamp or similar)
        json_files = list(Path(path).rglob("metrics.json"))
        if not json_files:
            return None
        metrics_file = json_files[0]
        
    with open(metrics_file, "r") as f:
        return json.load(f)

def _extract_rewards(metrics):
    """Return eval rewards when non-empty, otherwise fall back to episode rewards."""
    eval_rewards = metrics.get("eval_mean_rewards")
    if eval_rewards:
        return eval_rewards
    episode_rewards = metrics.get("episode_rewards")
    if episode_rewards:
        return episode_rewards
    return []


def analyze_ablations(base_dir="results/ablations", baseline_name="baseline"):
    base_path = Path(base_dir)
    if not base_path.exists():
        print(f"Error: Directory {base_dir} not found.")
        return

    ablations = [d.name for d in base_path.iterdir() if d.is_dir()]
    if not ablations:
        print("No ablation directories found.")
        return

    results = {}
    for name in ablations:
        m = load_metrics(base_path / name)
        if m:
            results[name] = m
        else:
            print(f"Warning: No metrics found for {name}")

    if baseline_name not in results:
        # Try finding a run that contains 'baseline' in its name
        fallback = [n for n in results.keys() if "baseline" in n]
        if fallback:
            baseline_name = fallback[0]
            print(f"Using fallback baseline: {baseline_name}")
        else:
            print(f"Error: Baseline run '{baseline_name}' not found. Found: {list(results.keys())}")
            return

    baseline_rewards = _extract_rewards(results[baseline_name])

    print(f"# DreamerV3 Ablation Study Comparison (Baseline: {baseline_name})\n")
    print("| Variant | Mean Reward | Mean Frags | Δ Baseline | P-Value (T-Test) |")
    print("| :--- | :--- | :--- | :--- | :--- |")

    for name, m in results.items():
        rewards = _extract_rewards(m)
        frags = m.get("frags") or [0.0]

        mean_reward = float(np.mean(rewards)) if rewards else 0.0
        mean_frags = float(np.mean(frags)) if frags else 0.0

        # T-Test vs Baseline
        if name != baseline_name and baseline_rewards and rewards:
            _, p_val = stats.ttest_ind(baseline_rewards, rewards, equal_var=False)
            delta = mean_reward - float(np.mean(baseline_rewards))
            p_str = f"{p_val:.4f}" if not np.isnan(p_val) else "N/A"
        else:
            delta = 0.0
            p_str = "-"

        print(f"| **{name}** | {mean_reward:.2f} | {mean_frags:.2f} | {delta:+.2f} | {p_str} |")

    # Generate Comparison Plot
    plt.figure(figsize=(10, 6))
    names = list(results.keys())
    reward_series = [_extract_rewards(results[n]) or [0.0] for n in names]
    means = [float(np.mean(r)) for r in reward_series]
    stds = [float(np.std(r)) for r in reward_series]

    plt.bar(names, means, yerr=stds, capsize=5, color='skyblue', edgecolor='navy')
    plt.ylabel("Mean Reward (last 100 eps or eval)")
    plt.title("DreamerV3 Ablation Performance Comparison")
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    plot_path = base_path / "ablation_comparison.png"
    plt.savefig(plot_path)
    print(f"\nPlot saved to: {plot_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze DreamerV3 Ablation Results")
    parser.add_argument("--dir", type=str, default="results/ablations", help="Base directory for ablations")
    parser.add_argument("--baseline", type=str, default="baseline", help="Name of the baseline run")
    args = parser.parse_args()
    
    analyze_ablations(base_dir=args.dir, baseline_name=args.baseline)
