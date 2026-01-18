"""
ProteusGNN: Adaptive Multi-Perspective Protein Graph Neural Network.

Main model that combines multi-perspective graph construction with
Mixture of Experts fusion for protein representation learning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Literal, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from proteusgnn.models.encoder import EdgeAwareGCN, global_mean_pool
from proteusgnn.models.moe import MixtureOfExperts, MoEOutput


@dataclass
class ProteusGNNConfig:
    """Configuration for ProteusGNN model."""

    # Node feature dimensions
    node_input_dim: int = 128
    node_hidden_dim: int = 256
    node_output_dim: int = 256

    # Edge feature dimensions (per perspective)
    physical_edge_dim: int = 3
    chemical_edge_dim: int = 2
    geometric_edge_dim: int = 5

    # GNN encoder settings
    num_gnn_layers: int = 3
    gnn_dropout: float = 0.1

    # MoE settings
    num_experts: int = 10
    num_selected_experts: int = 4
    moe_hidden_dim: int = 256
    load_balance_weight: float = 0.01

    # Classifier settings
    num_classes: int = 10
    classifier_hidden_dim: int = 256
    classifier_dropout: float = 0.2

    # Task type
    task_type: Literal["single_label", "multi_label"] = "single_label"

    # Auxiliary loss weight
    aux_loss_weight: float = 0.1


class PerspectiveEncoder(nn.Module):
    """
    Encoder for a single perspective.

    Combines edge feature projection with GNN encoding.
    """

    def __init__(
        self,
        node_input_dim: int,
        node_hidden_dim: int,
        node_output_dim: int,
        edge_dim: int,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Edge feature projection to standard dimension
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_dim, node_hidden_dim // 2),
            nn.LayerNorm(node_hidden_dim // 2),
            nn.GELU(),
            nn.Linear(node_hidden_dim // 2, node_hidden_dim),
        )

        # GNN encoder
        self.gnn = EdgeAwareGCN(
            in_channels=node_input_dim,
            hidden_channels=node_hidden_dim,
            out_channels=node_output_dim,
            edge_dim=node_hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Encode perspective-specific graph.

        Args:
            x: Node features (N, D_in)
            edge_index: Edge connectivity (2, E)
            edge_attr: Edge features (E, D_edge)
            batch: Batch assignment (N,)

        Returns:
            Node embeddings (N, D_out)
        """
        # Project edge features
        edge_emb = self.edge_proj(edge_attr)

        # GNN encoding
        node_emb = self.gnn(x, edge_index, edge_emb, batch)

        return node_emb


class ProteusGNN(nn.Module):
    """
    ProteusGNN: Multi-Perspective Graph Neural Network with Expert Fusion.

    Architecture:
    1. Three perspective-specific GNN encoders (Physical, Chemical, Geometric)
    2. Mixture of Experts module for adaptive perspective fusion
    3. Main classifier head for task prediction
    4. Auxiliary classifier for training stability
    """

    def __init__(self, config: Optional[ProteusGNNConfig] = None):
        """
        Args:
            config: Model configuration
        """
        super().__init__()

        self.config = config or ProteusGNNConfig()

        # Perspective-specific encoders
        self.physical_encoder = PerspectiveEncoder(
            node_input_dim=self.config.node_input_dim,
            node_hidden_dim=self.config.node_hidden_dim,
            node_output_dim=self.config.node_output_dim,
            edge_dim=self.config.physical_edge_dim,
            num_layers=self.config.num_gnn_layers,
            dropout=self.config.gnn_dropout,
        )

        self.chemical_encoder = PerspectiveEncoder(
            node_input_dim=self.config.node_input_dim,
            node_hidden_dim=self.config.node_hidden_dim,
            node_output_dim=self.config.node_output_dim,
            edge_dim=self.config.chemical_edge_dim,
            num_layers=self.config.num_gnn_layers,
            dropout=self.config.gnn_dropout,
        )

        self.geometric_encoder = PerspectiveEncoder(
            node_input_dim=self.config.node_input_dim,
            node_hidden_dim=self.config.node_hidden_dim,
            node_output_dim=self.config.node_output_dim,
            edge_dim=self.config.geometric_edge_dim,
            num_layers=self.config.num_gnn_layers,
            dropout=self.config.gnn_dropout,
        )

        # Mixture of Experts for perspective fusion
        self.moe = MixtureOfExperts(
            input_dim=self.config.node_output_dim,
            hidden_dim=self.config.moe_hidden_dim,
            output_dim=self.config.node_output_dim,
            num_experts=self.config.num_experts,
            num_selected=self.config.num_selected_experts,
            num_perspectives=3,
            load_balance_weight=self.config.load_balance_weight,
        )

        # Main classifier head
        fused_dim = self.config.node_output_dim * 3  # Concatenation of 3 perspectives
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, self.config.classifier_hidden_dim),
            nn.LayerNorm(self.config.classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.config.classifier_dropout),
            nn.Linear(self.config.classifier_hidden_dim, self.config.classifier_hidden_dim),
            nn.LayerNorm(self.config.classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.config.classifier_dropout),
            nn.Linear(self.config.classifier_hidden_dim, self.config.num_classes),
        )

        # Auxiliary classifier (uses pre-MoE features)
        aux_dim = self.config.node_output_dim * 3
        self.aux_classifier = nn.Sequential(
            nn.Linear(aux_dim, self.config.classifier_hidden_dim),
            nn.LayerNorm(self.config.classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.config.classifier_dropout),
            nn.Linear(self.config.classifier_hidden_dim, self.config.num_classes),
        )

    def encode_perspectives(
        self,
        node_features: Tensor,
        physical_edge_index: Tensor,
        physical_edge_attr: Tensor,
        chemical_edge_index: Tensor,
        chemical_edge_attr: Tensor,
        geometric_edge_index: Tensor,
        geometric_edge_attr: Tensor,
        batch: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Encode each perspective separately.

        Returns:
            Tuple of (physical_emb, chemical_emb, geometric_emb)
        """
        physical_emb = self.physical_encoder(
            node_features, physical_edge_index, physical_edge_attr, batch
        )
        chemical_emb = self.chemical_encoder(
            node_features, chemical_edge_index, chemical_edge_attr, batch
        )
        geometric_emb = self.geometric_encoder(
            node_features, geometric_edge_index, geometric_edge_attr, batch
        )

        return physical_emb, chemical_emb, geometric_emb

    def forward(
        self,
        node_features: Tensor,
        physical_edge_index: Tensor,
        physical_edge_attr: Tensor,
        chemical_edge_index: Tensor,
        chemical_edge_attr: Tensor,
        geometric_edge_index: Tensor,
        geometric_edge_attr: Tensor,
        batch: Tensor,
        return_embeddings: bool = False,
    ) -> Dict[str, Any]:
        """
        Forward pass through ProteusGNN.

        Args:
            node_features: Node features (N, D)
            physical_edge_index: Physical graph edges (2, E_phy)
            physical_edge_attr: Physical edge features (E_phy, D_phy)
            chemical_edge_index: Chemical graph edges (2, E_chem)
            chemical_edge_attr: Chemical edge features (E_chem, D_chem)
            geometric_edge_index: Geometric graph edges (2, E_geo)
            geometric_edge_attr: Geometric edge features (E_geo, D_geo)
            batch: Batch assignment (N,)
            return_embeddings: Whether to return intermediate embeddings

        Returns:
            Dictionary containing:
            - logits: Main classifier output (B, num_classes)
            - aux_logits: Auxiliary classifier output (B, num_classes)
            - load_balance_loss: MoE load balancing loss
            - expert_weights: Expert selection weights (if return_embeddings)
            - embeddings: Intermediate embeddings (if return_embeddings)
        """
        # 1. Encode each perspective
        physical_emb, chemical_emb, geometric_emb = self.encode_perspectives(
            node_features,
            physical_edge_index, physical_edge_attr,
            chemical_edge_index, chemical_edge_attr,
            geometric_edge_index, geometric_edge_attr,
            batch,
        )

        # 2. Pool to graph-level for auxiliary loss
        physical_graph = global_mean_pool(physical_emb, batch)
        chemical_graph = global_mean_pool(chemical_emb, batch)
        geometric_graph = global_mean_pool(geometric_emb, batch)

        # Auxiliary features (pre-MoE)
        aux_features = torch.cat([physical_graph, chemical_graph, geometric_graph], dim=-1)
        aux_logits = self.aux_classifier(aux_features)

        # 3. MoE fusion
        moe_output: MoEOutput = self.moe(
            physical_emb,
            chemical_emb,
            geometric_emb,
            batch=batch,
        )

        # 4. Main classification
        logits = self.classifier(moe_output.fused_representation)

        result = {
            "logits": logits,
            "aux_logits": aux_logits,
            "load_balance_loss": moe_output.load_balance_loss,
        }

        if return_embeddings:
            result["expert_weights"] = moe_output.expert_weights
            result["fused_embedding"] = moe_output.fused_representation
            result["perspective_embeddings"] = {
                "physical": physical_graph,
                "chemical": chemical_graph,
                "geometric": geometric_graph,
            }

        return result

    def compute_loss(
        self,
        logits: Tensor,
        aux_logits: Tensor,
        labels: Tensor,
        load_balance_loss: Tensor,
    ) -> Dict[str, Tensor]:
        """
        Compute combined training loss.

        Args:
            logits: Main classifier output (B, C)
            aux_logits: Auxiliary classifier output (B, C)
            labels: Ground truth labels
            load_balance_loss: MoE load balancing loss

        Returns:
            Dictionary with loss components
        """
        if self.config.task_type == "single_label":
            main_loss = F.cross_entropy(logits, labels)
            aux_loss = F.cross_entropy(aux_logits, labels)
        else:
            # Multi-label classification
            main_loss = F.binary_cross_entropy_with_logits(logits, labels.float())
            aux_loss = F.binary_cross_entropy_with_logits(aux_logits, labels.float())

        # Combined loss
        total_loss = (
            main_loss
            + self.config.aux_loss_weight * aux_loss
            + load_balance_loss
        )

        return {
            "total_loss": total_loss,
            "main_loss": main_loss,
            "aux_loss": aux_loss,
            "load_balance_loss": load_balance_loss,
        }

    @torch.no_grad()
    def predict(
        self,
        node_features: Tensor,
        physical_edge_index: Tensor,
        physical_edge_attr: Tensor,
        chemical_edge_index: Tensor,
        chemical_edge_attr: Tensor,
        geometric_edge_index: Tensor,
        geometric_edge_attr: Tensor,
        batch: Tensor,
    ) -> Tensor:
        """
        Make predictions (inference mode).

        Returns:
            Predictions (B,) for single-label or (B, C) for multi-label
        """
        self.eval()

        output = self.forward(
            node_features,
            physical_edge_index, physical_edge_attr,
            chemical_edge_index, chemical_edge_attr,
            geometric_edge_index, geometric_edge_attr,
            batch,
        )

        logits = output["logits"]

        if self.config.task_type == "single_label":
            return logits.argmax(dim=-1)
        else:
            return torch.sigmoid(logits)

    def get_expert_analysis(
        self,
        node_features: Tensor,
        physical_edge_index: Tensor,
        physical_edge_attr: Tensor,
        chemical_edge_index: Tensor,
        chemical_edge_attr: Tensor,
        geometric_edge_index: Tensor,
        geometric_edge_attr: Tensor,
        batch: Tensor,
    ) -> Dict[str, Tensor]:
        """
        Analyze expert selection patterns.

        Returns:
            Expert utilization frequencies per perspective
        """
        output = self.forward(
            node_features,
            physical_edge_index, physical_edge_attr,
            chemical_edge_index, chemical_edge_attr,
            geometric_edge_index, geometric_edge_attr,
            batch,
            return_embeddings=True,
        )

        return self.moe.get_expert_utilization(output["expert_weights"])


def create_model(
    num_classes: int,
    task_type: str = "single_label",
    node_input_dim: int = 128,
    **kwargs,
) -> ProteusGNN:
    """
    Factory function to create ProteusGNN model.

    Args:
        num_classes: Number of output classes
        task_type: "single_label" or "multi_label"
        node_input_dim: Input node feature dimension
        **kwargs: Additional config parameters

    Returns:
        Configured ProteusGNN model
    """
    config = ProteusGNNConfig(
        num_classes=num_classes,
        task_type=task_type,
        node_input_dim=node_input_dim,
        **kwargs,
    )

    return ProteusGNN(config)
