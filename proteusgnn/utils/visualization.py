"""
Visualization Utilities for ProteusGNN.

Provides tools for visualizing expert selection patterns, embeddings,
and model interpretability.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def plot_expert_selection(
    expert_weights: Dict[str, np.ndarray],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6),
) -> None:
    """
    Visualize expert selection frequency across perspectives.

    Args:
        expert_weights: Dictionary mapping perspective name to expert weights
        save_path: Path to save figure
        figsize: Figure size
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib required for visualization. Install with: pip install matplotlib")
        return

    perspectives = list(expert_weights.keys())
    num_experts = expert_weights[perspectives[0]].shape[-1]

    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(num_experts)
    width = 0.25
    colors = ["#2ecc71", "#3498db", "#e74c3c"]

    for i, (perspective, weights) in enumerate(expert_weights.items()):
        # Average weights across samples
        avg_weights = weights.mean(axis=0) if weights.ndim > 1 else weights
        ax.bar(x + i * width, avg_weights, width, label=perspective.capitalize(), color=colors[i])

    ax.set_xlabel("Expert Index")
    ax.set_ylabel("Selection Frequency")
    ax.set_title("Expert Selection Patterns Across Perspectives")
    ax.set_xticks(x + width)
    ax.set_xticklabels([f"Exp.{i+1}" for i in range(num_experts)])
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()

    plt.close()


def plot_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    method: str = "umap",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
    title: str = "Protein Embeddings",
    max_samples: int = 5000,
) -> None:
    """
    Visualize protein embeddings using dimensionality reduction.

    Args:
        embeddings: Embedding matrix (N, D)
        labels: Class labels (N,)
        method: Reduction method ("umap", "tsne", "pca")
        save_path: Path to save figure
        figsize: Figure size
        title: Plot title
        max_samples: Maximum samples to plot
    """
    try:
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA
    except ImportError:
        print("matplotlib and sklearn required. Install with: pip install matplotlib scikit-learn")
        return

    # Subsample if too many points
    if len(embeddings) > max_samples:
        idx = np.random.choice(len(embeddings), max_samples, replace=False)
        embeddings = embeddings[idx]
        labels = labels[idx]

    # Dimensionality reduction
    if method == "umap":
        try:
            from umap import UMAP
            reducer = UMAP(n_components=2, random_state=42)
        except ImportError:
            print("UMAP not installed. Falling back to PCA.")
            reducer = PCA(n_components=2)
    elif method == "tsne":
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
    else:
        reducer = PCA(n_components=2)

    reduced = reducer.fit_transform(embeddings)

    # Plot
    fig, ax = plt.subplots(figsize=figsize)

    unique_labels = np.unique(labels)
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        mask = labels == label
        ax.scatter(
            reduced[mask, 0],
            reduced[mask, 1],
            c=[colors[i]],
            label=f"Class {label}",
            alpha=0.6,
            s=20,
        )

    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.set_title(title)

    if len(unique_labels) <= 20:
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()

    plt.close()


def compute_clustering_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, float]:
    """
    Compute clustering quality metrics for embeddings.

    Args:
        embeddings: Embedding matrix (N, D)
        labels: Class labels (N,)

    Returns:
        Dictionary of metric names to values
    """
    from sklearn.metrics import silhouette_score, calinski_harabasz_score

    metrics = {}

    try:
        metrics["silhouette"] = silhouette_score(embeddings, labels)
    except Exception:
        metrics["silhouette"] = 0.0

    try:
        metrics["calinski_harabasz"] = calinski_harabasz_score(embeddings, labels)
    except Exception:
        metrics["calinski_harabasz"] = 0.0

    # Compute intra-class and inter-class distances
    intra_distances = []
    inter_distances = []

    unique_labels = np.unique(labels)

    for label in unique_labels:
        mask = labels == label
        class_embeddings = embeddings[mask]

        if len(class_embeddings) > 1:
            # Intra-class: average pairwise distance within class
            centroid = class_embeddings.mean(axis=0)
            dists = np.linalg.norm(class_embeddings - centroid, axis=1)
            intra_distances.append(dists.mean())

    # Inter-class: distance between class centroids
    centroids = []
    for label in unique_labels:
        mask = labels == label
        centroids.append(embeddings[mask].mean(axis=0))

    centroids = np.array(centroids)
    for i in range(len(centroids)):
        for j in range(i + 1, len(centroids)):
            inter_distances.append(np.linalg.norm(centroids[i] - centroids[j]))

    metrics["avg_intra_distance"] = np.mean(intra_distances) if intra_distances else 0.0
    metrics["avg_inter_distance"] = np.mean(inter_distances) if inter_distances else 0.0

    return metrics


def plot_training_curves(
    train_losses: List[float],
    val_losses: Optional[List[float]] = None,
    train_metrics: Optional[Dict[str, List[float]]] = None,
    val_metrics: Optional[Dict[str, List[float]]] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5),
) -> None:
    """
    Plot training and validation curves.

    Args:
        train_losses: Training losses per epoch
        val_losses: Validation losses per epoch
        train_metrics: Training metrics per epoch
        val_metrics: Validation metrics per epoch
        save_path: Path to save figure
        figsize: Figure size
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib required for visualization")
        return

    num_plots = 1
    if train_metrics or val_metrics:
        num_plots = 2

    fig, axes = plt.subplots(1, num_plots, figsize=figsize)
    if num_plots == 1:
        axes = [axes]

    # Loss plot
    epochs = range(1, len(train_losses) + 1)
    axes[0].plot(epochs, train_losses, "b-", label="Train Loss")
    if val_losses:
        axes[0].plot(epochs, val_losses, "r-", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Metrics plot
    if num_plots > 1:
        if train_metrics:
            for name, values in train_metrics.items():
                axes[1].plot(epochs[:len(values)], values, "--", label=f"Train {name}")
        if val_metrics:
            for name, values in val_metrics.items():
                axes[1].plot(epochs[:len(values)], values, "-", label=f"Val {name}")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Metric Value")
        axes[1].set_title("Training Metrics")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()

    plt.close()
