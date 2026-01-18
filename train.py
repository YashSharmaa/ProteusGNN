#!/usr/bin/env python3
"""
Training Script for ProteusGNN.

Supports training on various protein representation learning tasks
with multi-perspective graph construction and MoE fusion.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingLR
from tqdm import tqdm

from proteusgnn.models.proteusgnn import ProteusGNN, ProteusGNNConfig, create_model
from proteusgnn.data.datasets import (
    ProteinDataset,
    SyntheticProteinDataset,
    create_dataloaders,
    ProteinBatch,
)
from proteusgnn.utils.metrics import compute_all_metrics, MetricTracker


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_epoch(
    model: ProteusGNN,
    dataloader,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()

    total_loss = 0.0
    total_main_loss = 0.0
    total_aux_loss = 0.0
    total_lb_loss = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")

    for batch in pbar:
        batch = batch.to(device)

        optimizer.zero_grad()

        # Forward pass
        output = model(
            node_features=batch.node_features,
            physical_edge_index=batch.physical_edge_index,
            physical_edge_attr=batch.physical_edge_attr,
            chemical_edge_index=batch.chemical_edge_index,
            chemical_edge_attr=batch.chemical_edge_attr,
            geometric_edge_index=batch.geometric_edge_index,
            geometric_edge_attr=batch.geometric_edge_attr,
            batch=batch.batch,
        )

        # Compute loss
        losses = model.compute_loss(
            logits=output["logits"],
            aux_logits=output["aux_logits"],
            labels=batch.labels,
            load_balance_loss=output["load_balance_loss"],
        )

        # Backward pass
        losses["total_loss"].backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        # Track losses
        total_loss += losses["total_loss"].item()
        total_main_loss += losses["main_loss"].item()
        total_aux_loss += losses["aux_loss"].item()
        total_lb_loss += losses["load_balance_loss"].item()
        num_batches += 1

        pbar.set_postfix({
            "loss": f"{total_loss / num_batches:.4f}",
            "main": f"{total_main_loss / num_batches:.4f}",
        })

    return {
        "total_loss": total_loss / num_batches,
        "main_loss": total_main_loss / num_batches,
        "aux_loss": total_aux_loss / num_batches,
        "load_balance_loss": total_lb_loss / num_batches,
    }


@torch.no_grad()
def evaluate(
    model: ProteusGNN,
    dataloader,
    device: torch.device,
    task_type: str = "single_label",
) -> Dict[str, float]:
    """Evaluate model on a dataset."""
    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0.0
    num_batches = 0

    for batch in tqdm(dataloader, desc="Evaluating"):
        batch = batch.to(device)

        output = model(
            node_features=batch.node_features,
            physical_edge_index=batch.physical_edge_index,
            physical_edge_attr=batch.physical_edge_attr,
            chemical_edge_index=batch.chemical_edge_index,
            chemical_edge_attr=batch.chemical_edge_attr,
            geometric_edge_index=batch.geometric_edge_index,
            geometric_edge_attr=batch.geometric_edge_attr,
            batch=batch.batch,
        )

        losses = model.compute_loss(
            logits=output["logits"],
            aux_logits=output["aux_logits"],
            labels=batch.labels,
            load_balance_loss=output["load_balance_loss"],
        )

        total_loss += losses["total_loss"].item()
        num_batches += 1

        # Get predictions
        if task_type == "single_label":
            preds = output["logits"].cpu().numpy()
        else:
            preds = torch.sigmoid(output["logits"]).cpu().numpy()

        all_predictions.append(preds)
        all_labels.append(batch.labels.cpu().numpy())

    all_predictions = np.concatenate(all_predictions, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # Compute metrics
    metrics = compute_all_metrics(all_predictions, all_labels, task_type)
    metrics["loss"] = total_loss / num_batches

    return metrics


def save_checkpoint(
    model: ProteusGNN,
    optimizer: optim.Optimizer,
    scheduler,
    epoch: int,
    metrics: Dict[str, float],
    save_path: str,
) -> None:
    """Save training checkpoint."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "metrics": metrics,
        "config": model.config.__dict__,
    }
    torch.save(checkpoint, save_path)


def load_checkpoint(
    checkpoint_path: str,
    model: ProteusGNN,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler=None,
) -> int:
    """Load training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler and checkpoint.get("scheduler_state_dict"):
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return checkpoint.get("epoch", 0)


def main(args):
    """Main training function."""
    # Set seed
    set_seed(args.seed)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"{args.task}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create datasets
    if args.synthetic:
        print("Using synthetic data for demonstration...")
        train_dataset = SyntheticProteinDataset(
            num_samples=args.num_train_samples,
            min_length=50,
            max_length=200,
            num_classes=args.num_classes,
            task_type=args.task_type,
            seed=args.seed,
        )
        val_dataset = SyntheticProteinDataset(
            num_samples=args.num_train_samples // 5,
            min_length=50,
            max_length=200,
            num_classes=args.num_classes,
            task_type=args.task_type,
            seed=args.seed + 1,
        )
        test_dataset = SyntheticProteinDataset(
            num_samples=args.num_train_samples // 5,
            min_length=50,
            max_length=200,
            num_classes=args.num_classes,
            task_type=args.task_type,
            seed=args.seed + 2,
        )
    else:
        train_dataset = ProteinDataset(
            data_dir=args.data_dir,
            split="train",
            task=args.task,
        )
        val_dataset = ProteinDataset(
            data_dir=args.data_dir,
            split="val",
            task=args.task,
        )
        test_dataset = ProteinDataset(
            data_dir=args.data_dir,
            split="test",
            task=args.task,
        )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # Create dataloaders
    dataloaders = create_dataloaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Create model
    model = create_model(
        num_classes=args.num_classes,
        task_type=args.task_type,
        node_input_dim=args.node_dim,
        node_hidden_dim=args.hidden_dim,
        node_output_dim=args.hidden_dim,
        num_gnn_layers=args.num_layers,
        num_experts=args.num_experts,
        num_selected_experts=args.num_selected,
        gnn_dropout=args.dropout,
        aux_loss_weight=args.aux_weight,
    )
    model = model.to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    # Scheduler
    if args.scheduler == "multistep":
        scheduler = MultiStepLR(
            optimizer,
            milestones=[int(args.epochs * 0.5), int(args.epochs * 0.75)],
            gamma=0.1,
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    best_metric = 0.0
    metric_key = "accuracy" if args.task_type == "single_label" else "fmax"

    train_losses = []
    val_metrics_history = []

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*60}")

        # Train
        train_metrics = train_epoch(model, dataloaders["train"], optimizer, device, epoch)
        train_losses.append(train_metrics["total_loss"])

        # Validate
        val_metrics = evaluate(model, dataloaders["val"], device, args.task_type)
        val_metrics_history.append(val_metrics)

        print(f"\nTrain Loss: {train_metrics['total_loss']:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f}")
        print(f"Val {metric_key}: {val_metrics[metric_key]:.4f}")

        # Save best model
        if val_metrics[metric_key] > best_metric:
            best_metric = val_metrics[metric_key]
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_metrics,
                str(output_dir / "best_model.pt")
            )
            print(f"New best {metric_key}: {best_metric:.4f}")

        # Update scheduler
        scheduler.step()

        # Save latest checkpoint
        if epoch % args.save_every == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_metrics,
                str(output_dir / f"checkpoint_epoch{epoch}.pt")
            )

    # Load best model and test
    print(f"\n{'='*60}")
    print("Final Evaluation on Test Set")
    print(f"{'='*60}")

    load_checkpoint(str(output_dir / "best_model.pt"), model)
    test_metrics = evaluate(model, dataloaders["test"], device, args.task_type)

    print(f"\nTest Results:")
    for name, value in test_metrics.items():
        print(f"  {name}: {value:.4f}")

    # Save results
    results = {
        "config": vars(args),
        "train_losses": train_losses,
        "best_val_metric": best_metric,
        "test_metrics": test_metrics,
    }

    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_dir}")
    print(f"Best validation {metric_key}: {best_metric:.4f}")
    print(f"Test {metric_key}: {test_metrics[metric_key]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ProteusGNN")

    # Data arguments
    parser.add_argument("--data-dir", type=str, default="./data", help="Data directory")
    parser.add_argument("--task", type=str, default="fold", choices=["fold", "ec", "go", "reaction"])
    parser.add_argument("--task-type", type=str, default="single_label", choices=["single_label", "multi_label"])
    parser.add_argument("--num-classes", type=int, default=10, help="Number of classes")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data")
    parser.add_argument("--num-train-samples", type=int, default=1000, help="Synthetic train samples")

    # Model arguments
    parser.add_argument("--node-dim", type=int, default=128, help="Node feature dimension")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--num-layers", type=int, default=3, help="Number of GNN layers")
    parser.add_argument("--num-experts", type=int, default=10, help="Number of MoE experts")
    parser.add_argument("--num-selected", type=int, default=4, help="Number of selected experts")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate")
    parser.add_argument("--aux-weight", type=float, default=0.1, help="Auxiliary loss weight")

    # Training arguments
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="Weight decay")
    parser.add_argument("--scheduler", type=str, default="multistep", choices=["multistep", "cosine"])

    # Other arguments
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--save-every", type=int, default=10, help="Save checkpoint every N epochs")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")

    args = parser.parse_args()
    main(args)
