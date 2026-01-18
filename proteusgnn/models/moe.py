"""
Mixture of Experts (MoE) Module for Multi-Perspective Graph Fusion.

Implements the MoE framework that dynamically routes perspective-specific
representations to specialized experts, enabling learning of both
perspective-specific features and cross-perspective interactions.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class MoEOutput:
    """Output container for MoE module."""

    # Fused representations per perspective
    perspective_outputs: Dict[str, Tensor]  # {perspective_name: (B, N, D)}

    # Graph-level fused representation
    fused_representation: Tensor  # (B, D_fused)

    # Expert selection info for analysis
    expert_weights: Dict[str, Tensor]  # {perspective_name: (B, M)}
    expert_selections: Dict[str, Tensor]  # {perspective_name: (B, K)}

    # Load balancing loss
    load_balance_loss: Tensor


class Expert(nn.Module):
    """
    Single Expert Network.

    Each expert is a small GNN encoder that can specialize in processing
    inputs from specific perspectives or combinations of perspectives.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            output_dim: Output feature dimension
            num_layers: Number of layers
            dropout: Dropout probability
        """
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            out_dim = output_dim if i == num_layers - 1 else hidden_dim

            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU() if i < num_layers - 1 else nn.Identity(),
                nn.Dropout(dropout) if i < num_layers - 1 else nn.Identity(),
            ])

        self.network = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through expert network."""
        return self.network(x)


class GatingNetwork(nn.Module):
    """
    Gating Network for Expert Selection.

    Computes soft weights for each expert based on the input representation.
    Uses a simple FNN to produce gating logits.
    """

    def __init__(
        self,
        input_dim: int,
        num_experts: int,
        hidden_dim: Optional[int] = None,
        noise_std: float = 0.1,
    ):
        """
        Args:
            input_dim: Input feature dimension
            num_experts: Number of experts to gate
            hidden_dim: Hidden dimension (defaults to input_dim)
            noise_std: Standard deviation of gating noise during training
        """
        super().__init__()

        self.num_experts = num_experts
        self.noise_std = noise_std
        hidden_dim = hidden_dim or input_dim

        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_experts),
        )

    def forward(
        self,
        x: Tensor,
        add_noise: bool = True,
    ) -> Tensor:
        """
        Compute gating weights.

        Args:
            x: Input features (B, D) or (B, N, D)
            add_noise: Whether to add noise during training

        Returns:
            Gating logits (B, M) or (B, N, M)
        """
        logits = self.gate(x)

        # Add noise during training for exploration
        if self.training and add_noise and self.noise_std > 0:
            noise = torch.randn_like(logits) * self.noise_std
            logits = logits + noise

        return logits


class MixtureOfExperts(nn.Module):
    """
    Mixture of Experts Module for Multi-Perspective Fusion.

    Routes inputs from different perspectives to specialized experts,
    enabling the model to learn:
    1. Perspective-specific features (specialized experts)
    2. Cross-perspective interactions (shared experts)
    3. Global consensus across all perspectives (generalist experts)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_experts: int = 10,
        num_selected: int = 4,
        num_perspectives: int = 3,
        expert_layers: int = 2,
        dropout: float = 0.1,
        load_balance_weight: float = 0.01,
    ):
        """
        Args:
            input_dim: Input feature dimension per perspective
            hidden_dim: Hidden dimension for experts
            output_dim: Output dimension per perspective
            num_experts: Total number of experts (M)
            num_selected: Number of experts to select per input (K)
            num_perspectives: Number of input perspectives
            expert_layers: Number of layers per expert
            dropout: Dropout probability
            load_balance_weight: Weight for load balancing loss
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_experts = num_experts
        self.num_selected = num_selected
        self.num_perspectives = num_perspectives
        self.load_balance_weight = load_balance_weight

        # Shared expert pool
        self.experts = nn.ModuleList([
            Expert(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_layers=expert_layers,
                dropout=dropout,
            )
            for _ in range(num_experts)
        ])

        # Per-perspective gating networks
        self.gates = nn.ModuleDict({
            "physical": GatingNetwork(input_dim, num_experts),
            "chemical": GatingNetwork(input_dim, num_experts),
            "geometric": GatingNetwork(input_dim, num_experts),
        })

        # Auxiliary classifier head (per-perspective features -> task)
        self.aux_heads = nn.ModuleDict({
            "physical": nn.Linear(output_dim, output_dim),
            "chemical": nn.Linear(output_dim, output_dim),
            "geometric": nn.Linear(output_dim, output_dim),
        })

    def _compute_load_balance_loss(
        self,
        gates: Tensor,
        expert_mask: Tensor,
    ) -> Tensor:
        """
        Compute load balancing loss to encourage even expert utilization.

        Following Shazeer et al. (2017), we use:
        L_load = sum_i(f_i * P_i)

        where f_i is fraction of tokens routed to expert i,
        and P_i is average gate probability for expert i.
        """
        # gates: (B, M) - gating probabilities
        # expert_mask: (B, M) - binary mask of selected experts

        # Fraction of inputs routed to each expert
        f = expert_mask.float().mean(dim=0)

        # Average gate probability for each expert
        P = gates.mean(dim=0)

        # Load balance loss
        loss = self.num_experts * (f * P).sum()

        return loss

    def route_to_experts(
        self,
        x: Tensor,
        gate: GatingNetwork,
        return_all: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Route input through selected experts.

        Args:
            x: Input features (B, D) or (B, N, D)
            gate: Gating network to use
            return_all: Whether to return all expert outputs

        Returns:
            output: Expert-weighted output
            gates: Gating probabilities
            expert_mask: Binary selection mask
            load_loss: Load balancing loss
        """
        # Handle both graph-level and node-level inputs
        original_shape = x.shape
        if x.dim() == 3:
            batch_size, num_nodes, feat_dim = x.shape
            x_flat = x.view(-1, feat_dim)  # (B*N, D)
            is_node_level = True
        else:
            x_flat = x  # (B, D)
            is_node_level = False

        # Compute gating weights
        gate_logits = gate(x_flat)  # (B*N, M) or (B, M)
        gate_probs = F.softmax(gate_logits, dim=-1)

        # Select top-K experts
        top_k_gates, top_k_indices = torch.topk(
            gate_probs, self.num_selected, dim=-1
        )

        # Normalize selected gates
        top_k_gates = top_k_gates / (top_k_gates.sum(dim=-1, keepdim=True) + 1e-8)

        # Create expert selection mask
        expert_mask = torch.zeros_like(gate_probs)
        expert_mask.scatter_(1, top_k_indices, 1.0)

        # Compute expert outputs for selected experts only
        # For efficiency, we process all inputs through all selected experts
        # then weight by the gate values

        expert_outputs = torch.stack([
            expert(x_flat) for expert in self.experts
        ], dim=1)  # (B*N, M, D_out) or (B, M, D_out)

        # Weight by gating probabilities (only selected experts contribute)
        weighted_gate = gate_probs * expert_mask  # Zero out non-selected
        weighted_gate = weighted_gate / (weighted_gate.sum(dim=-1, keepdim=True) + 1e-8)

        output = (expert_outputs * weighted_gate.unsqueeze(-1)).sum(dim=1)

        # Compute load balance loss
        load_loss = self._compute_load_balance_loss(gate_probs, expert_mask)

        # Reshape back if node-level
        if is_node_level:
            output = output.view(batch_size, num_nodes, -1)
            gate_probs = gate_probs.view(batch_size, num_nodes, -1).mean(dim=1)
            expert_mask = expert_mask.view(batch_size, num_nodes, -1).mean(dim=1)

        return output, gate_probs, expert_mask, load_loss

    def forward(
        self,
        physical_features: Tensor,
        chemical_features: Tensor,
        geometric_features: Tensor,
        batch: Optional[Tensor] = None,
    ) -> MoEOutput:
        """
        Forward pass through MoE module.

        Args:
            physical_features: Physical perspective features (N, D) or (B, N, D)
            chemical_features: Chemical perspective features (N, D) or (B, N, D)
            geometric_features: Geometric perspective features (N, D) or (B, N, D)
            batch: Batch assignment for pooling (N,), optional

        Returns:
            MoEOutput containing fused representations and auxiliary info
        """
        perspective_inputs = {
            "physical": physical_features,
            "chemical": chemical_features,
            "geometric": geometric_features,
        }

        perspective_outputs = {}
        expert_weights = {}
        expert_selections = {}
        total_load_loss = 0.0

        # Route each perspective through MoE
        for name, features in perspective_inputs.items():
            output, gates, mask, load_loss = self.route_to_experts(
                features, self.gates[name]
            )

            perspective_outputs[name] = output
            expert_weights[name] = gates
            expert_selections[name] = (gates * mask).argmax(dim=-1)
            total_load_loss = total_load_loss + load_loss

        # Pool to graph-level if needed
        if batch is not None:
            # Node-level features, need to pool
            from proteusgnn.models.encoder import global_mean_pool

            graph_features = {}
            for name, features in perspective_outputs.items():
                graph_features[name] = global_mean_pool(features, batch)
        else:
            # Already graph-level
            graph_features = perspective_outputs

        # Compute auxiliary features for each perspective
        aux_features = {}
        for name, features in graph_features.items():
            aux_features[name] = self.aux_heads[name](features)

        # Fuse all perspectives through concatenation
        fused = torch.cat([graph_features[k] for k in sorted(graph_features.keys())], dim=-1)

        return MoEOutput(
            perspective_outputs=perspective_outputs,
            fused_representation=fused,
            expert_weights=expert_weights,
            expert_selections=expert_selections,
            load_balance_loss=total_load_loss * self.load_balance_weight,
        )

    def get_expert_utilization(
        self,
        expert_weights: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """
        Analyze expert utilization patterns across perspectives.

        Returns:
            Dictionary mapping perspective to expert utilization frequencies
        """
        utilization = {}
        for name, weights in expert_weights.items():
            # Average gate weights across batch
            avg_weights = weights.mean(dim=0)
            utilization[name] = avg_weights

        return utilization


class SparseMoE(MixtureOfExperts):
    """
    Sparse Mixture of Experts with improved efficiency.

    Uses sparse computation to only evaluate selected experts,
    reducing computational overhead for large expert pools.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_experts: int = 10,
        num_selected: int = 2,
        num_perspectives: int = 3,
        expert_layers: int = 2,
        dropout: float = 0.1,
        load_balance_weight: float = 0.01,
        capacity_factor: float = 1.25,
    ):
        """
        Args:
            capacity_factor: Multiplier for expert capacity (for load balancing)
        """
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_experts=num_experts,
            num_selected=num_selected,
            num_perspectives=num_perspectives,
            expert_layers=expert_layers,
            dropout=dropout,
            load_balance_weight=load_balance_weight,
        )

        self.capacity_factor = capacity_factor

    def route_to_experts(
        self,
        x: Tensor,
        gate: GatingNetwork,
        return_all: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Sparse routing that only computes selected expert outputs.
        """
        batch_size = x.shape[0]
        device = x.device

        # Compute gating weights
        gate_logits = gate(x)
        gate_probs = F.softmax(gate_logits, dim=-1)

        # Select top-K experts
        top_k_gates, top_k_indices = torch.topk(
            gate_probs, self.num_selected, dim=-1
        )

        # Normalize selected gates
        top_k_gates = top_k_gates / (top_k_gates.sum(dim=-1, keepdim=True) + 1e-8)

        # Create expert selection mask
        expert_mask = torch.zeros_like(gate_probs)
        expert_mask.scatter_(1, top_k_indices, 1.0)

        # Sparse expert evaluation
        output = torch.zeros(batch_size, self.output_dim, device=device)

        for k in range(self.num_selected):
            expert_idx = top_k_indices[:, k]  # (B,)
            gate_val = top_k_gates[:, k:k+1]  # (B, 1)

            # Group inputs by expert
            for e in range(self.num_experts):
                mask = expert_idx == e
                if mask.any():
                    expert_out = self.experts[e](x[mask])
                    output[mask] += gate_val[mask] * expert_out

        # Compute load balance loss
        load_loss = self._compute_load_balance_loss(gate_probs, expert_mask)

        return output, gate_probs, expert_mask, load_loss
