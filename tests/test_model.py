"""
Unit tests for ProteusGNN model components.
"""

import pytest
import numpy as np
import torch

from proteusgnn.models.encoder import EdgeAwareGCN, EdgeAwareGCNConv, global_mean_pool
from proteusgnn.models.moe import MixtureOfExperts, Expert, GatingNetwork
from proteusgnn.models.proteusgnn import ProteusGNN, ProteusGNNConfig
from proteusgnn.graphs.builder import MultiPerspectiveGraphBuilder, collate_protein_graphs
from proteusgnn.data.features import generate_synthetic_protein


class TestEdgeAwareGCN:
    """Tests for Edge-Aware GCN encoder."""

    def test_gcn_conv_forward(self):
        """Test single GCN conv layer."""
        in_channels = 64
        out_channels = 128
        edge_dim = 8
        num_nodes = 50
        num_edges = 200

        conv = EdgeAwareGCNConv(in_channels, out_channels, edge_dim)

        x = torch.randn(num_nodes, in_channels)
        edge_index = torch.randint(0, num_nodes, (2, num_edges))
        edge_attr = torch.randn(num_edges, edge_dim)

        out = conv(x, edge_index, edge_attr)

        assert out.shape == (num_nodes, out_channels)

    def test_gcn_encoder_forward(self):
        """Test full GCN encoder."""
        in_channels = 64
        hidden_channels = 128
        out_channels = 256
        edge_dim = 8
        num_nodes = 50
        num_edges = 200

        encoder = EdgeAwareGCN(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            edge_dim=edge_dim,
            num_layers=3,
        )

        x = torch.randn(num_nodes, in_channels)
        edge_index = torch.randint(0, num_nodes, (2, num_edges))
        edge_attr = torch.randn(num_edges, edge_dim)
        batch = torch.zeros(num_nodes, dtype=torch.long)

        out = encoder(x, edge_index, edge_attr, batch)

        assert out.shape == (num_nodes, out_channels)


class TestMixtureOfExperts:
    """Tests for MoE module."""

    def test_expert_forward(self):
        """Test single expert network."""
        input_dim = 128
        hidden_dim = 256
        output_dim = 128

        expert = Expert(input_dim, hidden_dim, output_dim)

        x = torch.randn(32, input_dim)
        out = expert(x)

        assert out.shape == (32, output_dim)

    def test_gating_network(self):
        """Test gating network."""
        input_dim = 128
        num_experts = 10

        gate = GatingNetwork(input_dim, num_experts)

        x = torch.randn(32, input_dim)
        logits = gate(x)

        assert logits.shape == (32, num_experts)

    def test_moe_forward(self):
        """Test full MoE module."""
        input_dim = 128
        nodes_per_graph = 12
        batch_size = 4
        num_nodes = nodes_per_graph * batch_size

        moe = MixtureOfExperts(
            input_dim=input_dim,
            hidden_dim=256,
            output_dim=input_dim,
            num_experts=10,
            num_selected=4,
        )

        # Create features for each perspective
        physical = torch.randn(num_nodes, input_dim)
        chemical = torch.randn(num_nodes, input_dim)
        geometric = torch.randn(num_nodes, input_dim)
        batch = torch.repeat_interleave(
            torch.arange(batch_size),
            nodes_per_graph,
        )

        output = moe(physical, chemical, geometric, batch)

        assert output.fused_representation.shape[0] == batch_size
        assert "physical" in output.expert_weights
        assert isinstance(output.load_balance_loss, torch.Tensor)


class TestProteusGNN:
    """Tests for main ProteusGNN model."""

    def test_model_forward(self):
        """Test full model forward pass."""
        # Generate synthetic data first to get correct dimensions
        from proteusgnn.graphs.builder import MultiPerspectiveGraphConfig
        graph_config = MultiPerspectiveGraphConfig(node_feature_dim=128)
        builder = MultiPerspectiveGraphBuilder(graph_config)
        proteins = [generate_synthetic_protein(50) for _ in range(4)]

        graphs = []
        for p in proteins:
            g = builder.build(
                coords=p["ca_coords"],
                residue_types=p["residue_types"],
                label=np.array(0),
            )
            graphs.append(g)

        batch = collate_protein_graphs(graphs)

        # Get actual node feature dimension from built graphs
        node_input_dim = batch["node_features"].shape[1]

        config = ProteusGNNConfig(
            node_input_dim=node_input_dim,
            node_hidden_dim=128,
            node_output_dim=128,
            num_classes=10,
            num_experts=6,
            num_selected_experts=2,
        )

        model = ProteusGNN(config)

        output = model(
            node_features=batch["node_features"],
            physical_edge_index=batch["physical_edge_index"],
            physical_edge_attr=batch["physical_edge_attr"],
            chemical_edge_index=batch["chemical_edge_index"],
            chemical_edge_attr=batch["chemical_edge_attr"],
            geometric_edge_index=batch["geometric_edge_index"],
            geometric_edge_attr=batch["geometric_edge_attr"],
            batch=batch["batch"],
        )

        assert output["logits"].shape == (4, 10)
        assert "aux_logits" in output
        assert "load_balance_loss" in output

    def test_model_loss(self):
        """Test loss computation."""
        config = ProteusGNNConfig(num_classes=10)
        model = ProteusGNN(config)

        logits = torch.randn(8, 10, requires_grad=True)
        aux_logits = torch.randn(8, 10, requires_grad=True)
        labels = torch.randint(0, 10, (8,))
        lb_loss = torch.tensor(0.01, requires_grad=True)

        losses = model.compute_loss(logits, aux_logits, labels, lb_loss)

        assert "total_loss" in losses
        assert "main_loss" in losses
        assert "aux_loss" in losses
        assert losses["total_loss"].requires_grad


class TestGraphBuilder:
    """Tests for multi-perspective graph construction."""

    def test_build_graph(self):
        """Test graph construction from synthetic protein."""
        builder = MultiPerspectiveGraphBuilder()

        protein = generate_synthetic_protein(100)

        graph = builder.build(
            coords=protein["ca_coords"],
            residue_types=protein["residue_types"],
        )

        assert graph.num_nodes == 100
        assert graph.physical_edge_index.shape[0] == 2
        assert graph.chemical_edge_index.shape[0] == 2
        assert graph.geometric_edge_index.shape[0] == 2

    def test_collate_graphs(self):
        """Test batching of graphs."""
        builder = MultiPerspectiveGraphBuilder()

        graphs = []
        for i in range(4):
            protein = generate_synthetic_protein(50 + i * 10)
            g = builder.build(
                coords=protein["ca_coords"],
                residue_types=protein["residue_types"],
                label=np.array(i % 3),
            )
            graphs.append(g)

        batch = collate_protein_graphs(graphs)

        assert batch["num_graphs"] == 4
        assert batch["batch"].max().item() == 3
        assert batch["labels"].shape == (4,)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
