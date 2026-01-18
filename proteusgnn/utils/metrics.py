"""
Evaluation Metrics for Protein Representation Learning.

Implements standard metrics for protein classification tasks including
Fmax for multi-label tasks and accuracy for single-label tasks.
"""

from __future__ import annotations

from typing import Tuple, Optional, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)


def compute_accuracy(
    predictions: np.ndarray,
    labels: np.ndarray,
    top_k: int = 1,
) -> float:
    """
    Compute top-k accuracy for single-label classification.

    Args:
        predictions: Predicted logits or probabilities (N, C)
        labels: Ground truth labels (N,)
        top_k: Consider correct if true label in top-k predictions

    Returns:
        Accuracy score
    """
    if predictions.ndim == 1:
        # Already argmax'd
        return accuracy_score(labels, predictions)

    if top_k == 1:
        pred_labels = predictions.argmax(axis=1)
        return accuracy_score(labels, pred_labels)

    # Top-k accuracy
    n_samples = len(labels)
    top_k_preds = np.argsort(predictions, axis=1)[:, -top_k:]
    correct = sum(labels[i] in top_k_preds[i] for i in range(n_samples))
    return correct / n_samples


def compute_fmax(
    predictions: np.ndarray,
    labels: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Compute Fmax (maximum F1 score over all thresholds) for multi-label classification.

    This is the standard metric for GO term and EC number prediction.

    Args:
        predictions: Predicted probabilities (N, C)
        labels: Ground truth binary labels (N, C)
        thresholds: Thresholds to evaluate (default: 0.01 to 1.0)

    Returns:
        Tuple of (fmax, optimal_threshold)
    """
    if thresholds is None:
        thresholds = np.arange(0.01, 1.01, 0.01)

    best_f1 = 0.0
    best_threshold = 0.5

    for threshold in thresholds:
        binary_preds = (predictions >= threshold).astype(int)

        # Compute precision and recall per sample, then average
        precisions = []
        recalls = []

        for i in range(len(labels)):
            pred_pos = binary_preds[i].sum()
            true_pos = labels[i].sum()
            correct = (binary_preds[i] * labels[i]).sum()

            if pred_pos > 0:
                precisions.append(correct / pred_pos)
            if true_pos > 0:
                recalls.append(correct / true_pos)

        if len(precisions) == 0 or len(recalls) == 0:
            continue

        avg_precision = np.mean(precisions)
        avg_recall = np.mean(recalls)

        if avg_precision + avg_recall > 0:
            f1 = 2 * avg_precision * avg_recall / (avg_precision + avg_recall)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

    return best_f1, best_threshold


def compute_aupr(
    predictions: np.ndarray,
    labels: np.ndarray,
    average: str = "micro",
) -> float:
    """
    Compute Area Under Precision-Recall Curve.

    Args:
        predictions: Predicted probabilities (N, C)
        labels: Ground truth binary labels (N, C)
        average: Averaging method ("micro", "macro", "samples")

    Returns:
        AUPR score
    """
    try:
        return average_precision_score(labels, predictions, average=average)
    except ValueError:
        return 0.0


def compute_auroc(
    predictions: np.ndarray,
    labels: np.ndarray,
    average: str = "micro",
) -> float:
    """
    Compute Area Under ROC Curve.

    Args:
        predictions: Predicted probabilities (N, C)
        labels: Ground truth binary labels (N, C)
        average: Averaging method

    Returns:
        AUROC score
    """
    try:
        return roc_auc_score(labels, predictions, average=average)
    except ValueError:
        return 0.0


def compute_all_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    task_type: str = "single_label",
) -> Dict[str, float]:
    """
    Compute comprehensive metrics based on task type.

    Args:
        predictions: Model predictions
        labels: Ground truth labels
        task_type: "single_label" or "multi_label"

    Returns:
        Dictionary of metric names to values
    """
    metrics = {}

    if task_type == "single_label":
        pred_labels = predictions.argmax(axis=1) if predictions.ndim > 1 else predictions

        metrics["accuracy"] = compute_accuracy(predictions, labels)
        metrics["top3_accuracy"] = compute_accuracy(predictions, labels, top_k=3)
        metrics["top5_accuracy"] = compute_accuracy(predictions, labels, top_k=5)

        # Macro F1
        metrics["macro_f1"] = f1_score(labels, pred_labels, average="macro", zero_division=0)

    else:  # multi_label
        fmax, threshold = compute_fmax(predictions, labels)
        metrics["fmax"] = fmax
        metrics["optimal_threshold"] = threshold
        metrics["aupr_micro"] = compute_aupr(predictions, labels, average="micro")
        metrics["aupr_macro"] = compute_aupr(predictions, labels, average="macro")
        metrics["auroc_micro"] = compute_auroc(predictions, labels, average="micro")

    return metrics


class MetricTracker:
    """
    Track and aggregate metrics during training/evaluation.
    """

    def __init__(self, metrics: List[str]):
        """
        Args:
            metrics: List of metric names to track
        """
        self.metrics = metrics
        self.reset()

    def reset(self):
        """Reset all tracked values."""
        self.values = {m: [] for m in self.metrics}
        self.counts = {m: 0 for m in self.metrics}

    def update(self, metric_dict: Dict[str, float], count: int = 1):
        """Update tracked metrics with new values."""
        for name, value in metric_dict.items():
            if name in self.values:
                self.values[name].append(value * count)
                self.counts[name] += count

    def compute(self) -> Dict[str, float]:
        """Compute average metrics."""
        result = {}
        for name in self.metrics:
            if self.counts[name] > 0:
                result[name] = sum(self.values[name]) / self.counts[name]
            else:
                result[name] = 0.0
        return result

    def summary(self) -> str:
        """Return formatted summary string."""
        computed = self.compute()
        parts = [f"{k}: {v:.4f}" for k, v in computed.items()]
        return " | ".join(parts)
