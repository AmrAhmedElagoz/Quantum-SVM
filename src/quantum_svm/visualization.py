"""All visualizations for the Quantum SVM benchmark."""

import os
from functools import partial
from typing import Callable, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pennylane as qml
import seaborn as sns

from quantum_svm.classifiers import Result

# ---------------------------------------------------------------------------
# Style defaults
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})

_PALETTE = sns.color_palette("Set2")


# ---------------------------------------------------------------------------
# Circuit diagrams
# ---------------------------------------------------------------------------

def _circuit_qnode(feature_map_fn: Callable, n_qubits: int) -> qml.QNode:
    """Build a QNode that applies the feature map and returns the state."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(x):
        feature_map_fn(x, wires=list(range(n_qubits)))
        return qml.state()

    return circuit


def plot_circuit(
    feature_map_fn: Callable,
    n_qubits: int,
    sample_x: np.ndarray,
    title: str,
    out_path: Optional[str] = None,
) -> plt.Figure:
    """Draw and optionally save a circuit diagram for one feature map."""
    circuit = _circuit_qnode(feature_map_fn, n_qubits)
    fig, ax = qml.draw_mpl(circuit, decimals=2, style="pennylane")(sample_x)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    if out_path:
        fig.savefig(out_path, bbox_inches="tight")
        print(f"  Saved: {out_path}")
    return fig


def plot_all_circuits(
    feature_maps: Dict[str, Callable],
    n_qubits: int,
    sample_x: np.ndarray,
    out_dir: str = "figures",
) -> None:
    """Draw one circuit diagram per feature map and save to ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    for name, fn in feature_maps.items():
        safe = name.lower().replace(" ", "_").replace("/", "_")
        path = os.path.join(out_dir, f"circuit_{safe}.png")
        plot_circuit(fn, n_qubits, sample_x, title=f"Feature Map: {name}",
                     out_path=path)
        plt.close("all")


# ---------------------------------------------------------------------------
# Kernel matrix heatmaps
# ---------------------------------------------------------------------------

def plot_kernel_heatmap(
    K: np.ndarray,
    title: str,
    n_show: int = 15,
    ax: Optional[plt.Axes] = None,
    out_path: Optional[str] = None,
) -> plt.Figure:
    """Plot a heatmap of the first ``n_show`` × ``n_show`` kernel entries."""
    K_sub = K[:n_show, :n_show]
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.get_figure()

    sns.heatmap(
        K_sub,
        ax=ax,
        cmap="viridis",
        square=True,
        linewidths=0.3,
        linecolor="white",
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "K(xᵢ, xⱼ)", "shrink": 0.8},
    )
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Sample index")
    ax.set_xticks(np.arange(n_show) + 0.5)
    ax.set_yticks(np.arange(n_show) + 0.5)
    ax.set_xticklabels(range(n_show), fontsize=8)
    ax.set_yticklabels(range(n_show), fontsize=8, rotation=0)

    if standalone:
        fig.tight_layout()
        if out_path:
            fig.savefig(out_path, bbox_inches="tight")
            print(f"  Saved: {out_path}")
    return fig


def plot_all_kernel_heatmaps(
    kernel_matrices: Dict[str, np.ndarray],
    n_show: int = 15,
    out_dir: str = "figures",
) -> None:
    """Plot side-by-side heatmaps for each quantum kernel."""
    os.makedirs(out_dir, exist_ok=True)
    n = len(kernel_matrices)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, K) in zip(axes, kernel_matrices.items()):
        plot_kernel_heatmap(K, title=name, n_show=n_show, ax=ax)

    fig.suptitle(f"Quantum Kernel Matrices (first {n_show} samples)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, "kernel_heatmaps.png")
    fig.savefig(path, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close("all")


# ---------------------------------------------------------------------------
# Classification report heatmap
# ---------------------------------------------------------------------------

def plot_classification_report_heatmap(
    result: Result,
    out_dir: str = "figures",
) -> None:
    """Render one classification report as a coloured table."""
    os.makedirs(out_dir, exist_ok=True)
    from sklearn.metrics import classification_report as _cr
    import re

    lines = result.report.strip().split("\n")
    # Parse rows (skip header lines without numbers)
    rows, row_labels = [], []
    for line in lines:
        parts = line.split()
        if len(parts) >= 4:
            try:
                vals = [float(p) for p in parts[-4:]]
                rows.append(vals[:3])  # precision, recall, f1
                row_labels.append(" ".join(parts[:-4]) or parts[0])
            except ValueError:
                pass

    if not rows:
        return

    data = np.array(rows)
    cols = ["Precision", "Recall", "F1-score"]

    fig, ax = plt.subplots(figsize=(6, max(3, 0.6 * len(rows) + 1.5)))
    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontweight="bold")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    plt.colorbar(im, ax=ax, label="Score", shrink=0.8)
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                    fontsize=10, color="black")
    ax.set_title(f"Classification Report — {result.name}",
                 fontweight="bold", pad=10)
    fig.tight_layout()
    safe = result.name.lower().replace(" ", "_").replace("/", "_")
    path = os.path.join(out_dir, f"report_{safe}.png")
    fig.savefig(path, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close("all")


# ---------------------------------------------------------------------------
# Benchmark comparison bar chart
# ---------------------------------------------------------------------------

def plot_comparison(
    results: List[Result],
    out_dir: str = "figures",
) -> None:
    """Bar chart comparing accuracy and macro-F1 across all classifiers."""
    os.makedirs(out_dir, exist_ok=True)
    names = [r.name for r in results]
    accuracies = [r.accuracy for r in results]
    f1s = [r.f1_macro for r in results]

    x = np.arange(len(names))
    w = 0.38

    fig, ax = plt.subplots(figsize=(max(8, 1.4 * len(names)), 5))
    bars_acc = ax.bar(x - w / 2, accuracies, w, label="Accuracy",
                      color=_PALETTE[0], edgecolor="white")
    bars_f1 = ax.bar(x + w / 2, f1s, w, label="Macro F1",
                     color=_PALETTE[1], edgecolor="white")

    for bar in (*bars_acc, *bars_f1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Classifier Benchmark: Quantum vs Classical SVM",
                 fontweight="bold")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    fig.tight_layout()
    path = os.path.join(out_dir, "benchmark_comparison.png")
    fig.savefig(path, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close("all")


# ---------------------------------------------------------------------------
# Summary table (console)
# ---------------------------------------------------------------------------

def print_summary_table(results: List[Result]) -> None:
    """Print a formatted summary table to stdout."""
    sep = "-" * 72
    print(f"\n{sep}")
    print(f"{'Classifier':<30}{'Accuracy':>10}{'Macro F1':>12}"
          f"{'CV Score':>12}  Best params")
    print(sep)
    for r in results:
        params_str = ", ".join(f"{k}={v}" for k, v in r.best_params.items())
        print(f"{r.name:<30}{r.accuracy:>10.4f}{r.f1_macro:>12.4f}"
              f"{r.cv_best_score:>12.4f}  {params_str}")
    print(sep)
