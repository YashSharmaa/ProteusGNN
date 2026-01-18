#!/usr/bin/env python3
"""
Demo Script for ProteusGNN.

Demonstrates the multi-perspective graph construction and MoE fusion
on synthetic protein data.
"""

from __future__ import annotations

import numpy as np
import torch

from proteusgnn import ProteusGNN, MultiPerspectiveGraphBuilder
from proteusgnn.models.proteusgnn import ProteusGNNConfig
from proteusgnn.graphs.builder import MultiPerspectiveGraphConfig, collate_protein_graphs
from proteusgnn.data.features import generate_synthetic_protein
from proteusgnn.utils.metrics import compute_all_metrics


def main():
    print("=" * 60)
    print("ProteusGNN Demo: Multi-Perspective Protein Graph Learning")
    print("=" * 60)

    # Set random seed
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # Configuration
    num_classes = 10
    batch_size = 4

    # 1. Generate synthetic protein data
    print("\n[1] Generating synthetic protein structures...")
    proteins = []
    labels = []

    for i in range(batch_size):
        length = np.random.randint(50, 150)
        protein = generate_synthetic_protein(length, random_state=i)
        proteins.append(protein)
        labels.append(np.random.randint(0, num_classes))

    print(f"    Generated {batch_size} proteins")
    print(f"    Lengths: {[len(p['ca_coords']) for p in proteins]}")

    # 2. Build multi-perspective graphs
    print("\n[2] Building multi-perspective graphs...")

    graph_config = MultiPerspectiveGraphConfig(
        energy_threshold=-1.0,
        geometric_radius=8.0,
        chemical_top_k=20,
    )
    graph_builder = MultiPerspectiveGraphBuilder(graph_config)

    protein_graphs = []
    for protein, label in zip(proteins, labels):
        graph = graph_builder.build(
            coords=protein["ca_coords"],
            residue_types=protein["residue_types"],
            c_coords=protein["c_coords"],
            n_coords=protein["n_coords"],
            label=np.array(label),
        )
        protein_graphs.append(graph)

    # Analyze graph structure
    for i, g in enumerate(protein_graphs):
        print(f"    Protein {i+1}:")
        print(f"      - Nodes: {g.num_nodes}")
        print(f"      - Physical edges: {g.physical_edge_index.shape[1]}")
        print(f"      - Chemical edges: {g.chemical_edge_index.shape[1]}")
        print(f"      - Geometric edges: {g.geometric_edge_index.shape[1]}")

    # 3. Batch the graphs
    print("\n[3] Batching protein graphs...")
    batch = collate_protein_graphs(protein_graphs)

    print(f"    Total nodes: {batch['node_features'].shape[0]}")
    print(f"    Batch assignment shape: {batch['batch'].shape}")

    # 4. Create model
    print("\n[4] Creating ProteusGNN model...")

    model_config = ProteusGNNConfig(
        node_input_dim=batch["node_features"].shape[1],
        node_hidden_dim=128,
        node_output_dim=128,
        num_classes=num_classes,
        num_experts=10,
        num_selected_experts=4,
        task_type="single_label",
    )
    model = ProteusGNN(model_config).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"    Model parameters: {num_params:,}")

    # Move batch to device
    batch_tensors = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }

    # 5. Forward pass
    print("\n[5] Running forward pass...")

    model.eval()
    with torch.no_grad():
        output = model(
            node_features=batch_tensors["node_features"],
            physical_edge_index=batch_tensors["physical_edge_index"],
            physical_edge_attr=batch_tensors["physical_edge_attr"],
            chemical_edge_index=batch_tensors["chemical_edge_index"],
            chemical_edge_attr=batch_tensors["chemical_edge_attr"],
            geometric_edge_index=batch_tensors["geometric_edge_index"],
            geometric_edge_attr=batch_tensors["geometric_edge_attr"],
            batch=batch_tensors["batch"],
            return_embeddings=True,
        )

    print(f"    Logits shape: {output['logits'].shape}")
    print(f"    Fused embedding shape: {output['fused_embedding'].shape}")

    # 6. Analyze expert selection
    print("\n[6] Analyzing expert selection patterns...")

    for perspective, weights in output["expert_weights"].items():
        avg_weights = weights.mean(dim=0).cpu().numpy()
        top_experts = np.argsort(avg_weights)[-3:][::-1]
        print(f"    {perspective.capitalize()} perspective:")
        print(f"      Top-3 experts: {top_experts + 1}")
        print(f"      Weights: {avg_weights[top_experts].round(3)}")

    # 7. Make predictions
    print("\n[7] Making predictions...")

    predictions = output["logits"].argmax(dim=-1).cpu().numpy()
    true_labels = np.array(labels)

    print(f"    Predictions: {predictions}")
    print(f"    True labels: {true_labels}")

    # 8. Compute metrics
    print("\n[8] Computing metrics...")

    logits_np = output["logits"].cpu().numpy()
    metrics = compute_all_metrics(logits_np, true_labels, task_type="single_label")

    for name, value in metrics.items():
        print(f"    {name}: {value:.4f}")

    # 9. Training step demo
    print("\n[9] Demo training step...")

    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    output = model(
        node_features=batch_tensors["node_features"],
        physical_edge_index=batch_tensors["physical_edge_index"],
        physical_edge_attr=batch_tensors["physical_edge_attr"],
        chemical_edge_index=batch_tensors["chemical_edge_index"],
        chemical_edge_attr=batch_tensors["chemical_edge_attr"],
        geometric_edge_index=batch_tensors["geometric_edge_index"],
        geometric_edge_attr=batch_tensors["geometric_edge_attr"],
        batch=batch_tensors["batch"],
    )

    losses = model.compute_loss(
        logits=output["logits"],
        aux_logits=output["aux_logits"],
        labels=batch_tensors["labels"],
        load_balance_loss=output["load_balance_loss"],
    )

    optimizer.zero_grad()
    losses["total_loss"].backward()
    optimizer.step()

    print(f"    Total loss: {losses['total_loss'].item():.4f}")
    print(f"    Main loss: {losses['main_loss'].item():.4f}")
    print(f"    Auxiliary loss: {losses['aux_loss'].item():.4f}")
    print(f"    Load balance loss: {losses['load_balance_loss'].item():.4f}")

    print("\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
