"""
Generate figures for ICML paper from experiment results.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("colorblind")

METHODS = {
    "standard": "Standard",
    "replay": "Uniform Replay",
    "per": "PER",
    "error_memory": "Error Memory (Ours)"
}

COLORS = {
    "standard": "#1f77b4",
    "replay": "#ff7f0e",
    "per": "#2ca02c",
    "error_memory": "#d62728"
}


def load_results(path: Path) -> List[Dict]:
    """Load JSON results file."""
    with open(path) as f:
        return json.load(f)


def plot_classification_accuracy(results: List[Dict], output_path: Path):
    """Plot accuracy vs noise rate for all methods."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    noise_rates = [0.1, 0.2]
    
    for method in ["standard", "replay", "per", "error_memory"]:
        accuracies = []
        for noise in noise_rates:
            for r in results:
                if r["config"]["method"] == method and r["config"]["noise_rate"] == noise:
                    accuracies.append(r["metrics"]["final_accuracy"])
        
        ax.plot(noise_rates, accuracies, 'o-', 
                label=METHODS[method], color=COLORS[method], 
                linewidth=2, markersize=8)
    
    ax.set_xlabel("Label Noise Rate", fontsize=12)
    ax.set_ylabel("Test Accuracy", fontsize=12)
    ax.set_title("MNIST Classification with Label Noise", fontsize=14)
    ax.legend(loc="lower left", fontsize=10)
    ax.set_xticks(noise_rates)
    ax.set_xticklabels([f"{n:.0%}" for n in noise_rates])
    ax.set_ylim([0.8, 1.0])
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")


def plot_repeated_error_rate(results: List[Dict], output_path: Path):
    """Bar chart of repeated error rates."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    x = np.arange(2)  # Two noise rates
    width = 0.2
    
    for i, method in enumerate(["standard", "replay", "per", "error_memory"]):
        rates = []
        for noise in [0.1, 0.2]:
            for r in results:
                if r["config"]["method"] == method and r["config"]["noise_rate"] == noise:
                    rates.append(r["metrics"]["repeated_error_rate"])
        
        ax.bar(x + i * width, rates, width, 
               label=METHODS[method], color=COLORS[method])
    
    ax.set_xlabel("Label Noise Rate", fontsize=12)
    ax.set_ylabel("Repeated Error Rate", fontsize=12)
    ax.set_title("Repeated Error Rate (Lower is Better)", fontsize=14)
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(["10%", "20%"])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")


def plot_learning_curves(results: List[Dict], output_path: Path, noise: float = 0.1):
    """Plot learning curves for all methods."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    for method in ["standard", "replay", "per", "error_memory"]:
        for r in results:
            if r["config"]["method"] == method and r["config"]["noise_rate"] == noise:
                losses = r["metrics"]["loss_history"]
                steps = np.arange(len(losses)) * 10  # Subsampled by 10
                
                # Smooth with rolling average
                window = 10
                smoothed = np.convolve(losses, np.ones(window)/window, mode='valid')
                
                ax.plot(steps[:len(smoothed)], smoothed, 
                        label=METHODS[method], color=COLORS[method],
                        linewidth=1.5, alpha=0.8)
    
    ax.set_xlabel("Training Steps", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(f"Learning Curves (Noise Rate = {noise:.0%})", fontsize=14)
    ax.legend(fontsize=10)
    ax.set_xlim([0, None])
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")


def plot_rl_results(results: List[Dict], output_path: Path):
    """Plot RL experiment results."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Average reward vs noise
    ax = axes[0]
    noise_levels = [0.1, 0.2, 0.3]
    
    for method in ["standard", "replay", "per", "error_memory"]:
        rewards = []
        for noise in noise_levels:
            for r in results:
                if r["config"]["method"] == method and r["config"]["transition_noise"] == noise:
                    rewards.append(r["metrics"]["final_avg_reward"])
        
        ax.plot(noise_levels, rewards, 'o-', 
                label=METHODS[method], color=COLORS[method],
                linewidth=2, markersize=8)
    
    ax.set_xlabel("Transition Noise", fontsize=12)
    ax.set_ylabel("Average Reward", fontsize=12)
    ax.set_title("GridWorld: Reward vs Noise", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Trap visits
    ax = axes[1]
    x = np.arange(3)
    width = 0.2
    
    for i, method in enumerate(["standard", "replay", "per", "error_memory"]):
        traps = []
        for noise in noise_levels:
            for r in results:
                if r["config"]["method"] == method and r["config"]["transition_noise"] == noise:
                    traps.append(r["metrics"]["total_trap_visits"])
        
        ax.bar(x + i * width, traps, width,
               label=METHODS[method], color=COLORS[method])
    
    ax.set_xlabel("Transition Noise", fontsize=12)
    ax.set_ylabel("Total Trap Visits", fontsize=12)
    ax.set_title("GridWorld: Trap Visits (Lower is Better)", fontsize=14)
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(["0.1", "0.2", "0.3"])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")


def create_summary_table(classification_results: List[Dict], rl_results: List[Dict]) -> str:
    """Generate LaTeX summary table."""
    
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Summary of Results}",
        "\\label{tab:results}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Method & MNIST Acc. & Repeated Err. & GridWorld & Trap Visits \\\\",
        "\\midrule"
    ]
    
    for method in ["standard", "replay", "per", "error_memory"]:
        # MNIST with 10% noise
        mnist_acc = None
        repeated_err = None
        for r in classification_results:
            if r["config"]["method"] == method and r["config"]["noise_rate"] == 0.1:
                mnist_acc = r["metrics"]["final_accuracy"]
                repeated_err = r["metrics"]["repeated_error_rate"]
        
        # GridWorld with 0.2 noise
        gw_reward = None
        trap_visits = None
        for r in rl_results:
            if r["config"]["method"] == method and r["config"]["transition_noise"] == 0.2:
                gw_reward = r["metrics"]["final_avg_reward"]
                trap_visits = r["metrics"]["total_trap_visits"]
        
        name = METHODS[method]
        if method == "error_memory":
            name = "\\textbf{" + name + "}"
        
        lines.append(f"{name} & {mnist_acc:.2%} & {repeated_err:.2%} & {gw_reward:.1f} & {trap_visits} \\\\")
    
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}"
    ])
    
    return "\n".join(lines)


def main():
    # Paths
    base_path = Path(__file__).parent.parent
    figures_path = base_path / "paper" / "figures"
    figures_path.mkdir(exist_ok=True)
    
    # Load results
    classification_path = base_path / "experiments" / "supervised" / "results" / "classification_results.json"
    rl_path = base_path / "experiments" / "rl" / "results" / "rl_results.json"
    
    if classification_path.exists():
        print("Loading classification results...")
        classification_results = load_results(classification_path)
        
        plot_classification_accuracy(
            classification_results,
            figures_path / "classification_accuracy.png"
        )
        plot_repeated_error_rate(
            classification_results,
            figures_path / "repeated_error_rate.png"
        )
        plot_learning_curves(
            classification_results,
            figures_path / "learning_curves.png"
        )
    else:
        print(f"Classification results not found: {classification_path}")
        classification_results = []
    
    if rl_path.exists():
        print("Loading RL results...")
        rl_results = load_results(rl_path)
        
        plot_rl_results(
            rl_results,
            figures_path / "rl_results.png"
        )
    else:
        print(f"RL results not found: {rl_path}")
        rl_results = []
    
    # Generate LaTeX table
    if classification_results and rl_results:
        table = create_summary_table(classification_results, rl_results)
        table_path = figures_path / "results_table.tex"
        with open(table_path, "w") as f:
            f.write(table)
        print(f"Saved: {table_path}")
    
    print("\nDone! Generated figures in paper/figures/")


if __name__ == "__main__":
    main()
