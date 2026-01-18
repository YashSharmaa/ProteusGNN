"""
Edge-Aware Graph Convolutional Network Encoder.

Implements the GNN encoder that incorporates edge features into the
message passing mechanism, enabling the model to leverage rich
structural information encoded in the edges.
"""

from __future__ import annotations

from typing import Optional, Tuple, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax, degree
from einops import rearrange


class EdgeAwareGCNConv(MessagePassing):
    """
    Edge-Aware Graph Convolutional Layer.

    Updates node features using edge-modulated message passing:
    h_i^{l+1} = sigma(sum_{j in N(i)} (1/sqrt(d_i * d_j)) * (h_j * W_n) * (e_ij * W_e))

    where:
    - h_j is the feature of neighbor j
    - e_ij is the edge feature between i and j
    - W_n and W_e are learnable weight matrices
    - d_i and d_j are node degrees for normalization
    - * denotes element-wise product
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_dim: int,
        bias: bool = True,
        aggr: str = "add",
        normalize: bool = True,
    ):
        """
        Args:
            in_channels: Input node feature dimension
            out_channels: Output node feature dimension
            edge_dim: Edge feature dimension
            bias: Whether to use bias
            aggr: Aggregation method
            normalize: Whether to apply symmetric normalization
        """
        super().__init__(aggr=aggr)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_dim = edge_dim
        self.normalize = normalize

        # Node feature transformation
        self.lin_node = nn.Linear(in_channels, out_channels, bias=False)

        # Edge feature transformation (project to same dim as node features)
        self.lin_edge = nn.Linear(edge_dim, out_channels, bias=False)

        # Optional bias
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_node.weight)
        nn.init.xavier_uniform_(self.lin_edge.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        size: Optional[Tuple[int, int]] = None,
    ) -> Tensor:
        """
        Forward pass.

        Args:
            x: Node features (N, in_channels)
            edge_index: Edge connectivity (2, E)
            edge_attr: Edge features (E, edge_dim)
            size: Size tuple for bipartite graphs

        Returns:
            Updated node features (N, out_channels)
        """
        # Transform node features
        x = self.lin_node(x)

        # Transform edge features
        edge_attr = self.lin_edge(edge_attr)

        # Compute normalization coefficients
        if self.normalize:
            row, col = edge_index
            deg = degree(col, x.size(0), dtype=x.dtype)
            deg_inv_sqrt = deg.pow(-0.5)
            deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
            norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        else:
            norm = None

        # Message passing
        out = self.propagate(
            edge_index,
            x=x,
            edge_attr=edge_attr,
            norm=norm,
            size=size,
        )

        if self.bias is not None:
            out = out + self.bias

        return out

    def message(
        self,
        x_j: Tensor,
        edge_attr: Tensor,
        norm: Optional[Tensor],
    ) -> Tensor:
        """Compute messages from neighbors."""
        # Element-wise product of node and edge features
        msg = x_j * edge_attr

        # Apply normalization
        if norm is not None:
            msg = msg * norm.view(-1, 1)

        return msg

    def update(self, aggr_out: Tensor) -> Tensor:
        """Update node embeddings after aggregation."""
        return aggr_out


class EdgeAwareGCN(nn.Module):
    """
    Multi-layer Edge-Aware Graph Convolutional Network.

    Stacks multiple EdgeAwareGCNConv layers with residual connections,
    layer normalization, and dropout for robust protein graph encoding.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        edge_dim: int,
        num_layers: int = 3,
        dropout: float = 0.1,
        activation: Literal["relu", "gelu", "elu"] = "gelu",
        residual: bool = True,
        layer_norm: bool = True,
    ):
        """
        Args:
            in_channels: Input node feature dimension
            hidden_channels: Hidden layer dimension
            out_channels: Output dimension
            edge_dim: Edge feature dimension
            num_layers: Number of GCN layers
            dropout: Dropout probability
            activation: Activation function type
            residual: Whether to use residual connections
            layer_norm: Whether to use layer normalization
        """
        super().__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.residual = residual
        self.layer_norm = layer_norm

        # Activation function
        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "elu":
            self.activation = nn.ELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Input projection (if needed)
        if in_channels != hidden_channels:
            self.input_proj = nn.Linear(in_channels, hidden_channels)
        else:
            self.input_proj = nn.Identity()

        # GCN layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList() if layer_norm else None

        for i in range(num_layers):
            self.convs.append(
                EdgeAwareGCNConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    edge_dim=edge_dim,
                )
            )
            if layer_norm:
                self.norms.append(nn.LayerNorm(hidden_channels))

        # Output projection
        if hidden_channels != out_channels:
            self.output_proj = nn.Linear(hidden_channels, out_channels)
        else:
            self.output_proj = nn.Identity()

        # Dropout
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Optional[Tensor] = None,
        return_all_layers: bool = False,
    ) -> Tensor:
        """
        Forward pass through the GCN encoder.

        Args:
            x: Node features (N, in_channels)
            edge_index: Edge connectivity (2, E)
            edge_attr: Edge features (E, edge_dim)
            batch: Batch assignment (N,), optional
            return_all_layers: Whether to return intermediate representations

        Returns:
            Node embeddings (N, out_channels)
            or list of embeddings if return_all_layers=True
        """
        all_layer_outputs = []

        # Input projection
        x = self.input_proj(x)

        # Apply GCN layers
        for i, conv in enumerate(self.convs):
            # Store residual
            residual = x

            # Graph convolution
            x = conv(x, edge_index, edge_attr)

            # Layer normalization
            if self.norms is not None:
                x = self.norms[i](x)

            # Activation
            x = self.activation(x)

            # Dropout
            x = self.drop(x)

            # Residual connection
            if self.residual:
                x = x + residual

            if return_all_layers:
                all_layer_outputs.append(x)

        # Output projection
        x = self.output_proj(x)

        if return_all_layers:
            all_layer_outputs.append(x)
            return all_layer_outputs

        return x


class MultiHeadEdgeAwareGCNConv(MessagePassing):
    """
    Multi-Head Edge-Aware Graph Convolutional Layer.

    Uses multiple attention heads to capture different aspects of
    the edge-modulated message passing.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_dim: int,
        num_heads: int = 4,
        concat: bool = True,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__(aggr="add")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_dim = edge_dim
        self.num_heads = num_heads
        self.concat = concat
        self.dropout = dropout

        # Per-head dimension
        self.head_dim = out_channels // num_heads if concat else out_channels

        # Query, Key, Value projections for nodes
        self.q_proj = nn.Linear(in_channels, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(in_channels, num_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(in_channels, num_heads * self.head_dim, bias=False)

        # Edge feature projection
        self.edge_proj = nn.Linear(edge_dim, num_heads * self.head_dim, bias=False)

        # Output projection
        if concat:
            self.out_proj = nn.Linear(num_heads * self.head_dim, out_channels, bias=bias)
        else:
            self.out_proj = nn.Linear(self.head_dim, out_channels, bias=bias)

        self.drop = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.edge_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
    ) -> Tensor:
        """Forward pass with multi-head attention."""
        # Project to Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Project edge features
        edge_emb = self.edge_proj(edge_attr)

        # Message passing
        out = self.propagate(
            edge_index,
            q=q,
            k=k,
            v=v,
            edge_emb=edge_emb,
        )

        # Output projection
        out = self.out_proj(out)

        return out

    def message(
        self,
        q_i: Tensor,
        k_j: Tensor,
        v_j: Tensor,
        edge_emb: Tensor,
        index: Tensor,
    ) -> Tensor:
        """Compute attention-weighted messages."""
        # Reshape for multi-head
        q_i = rearrange(q_i, "e (h d) -> e h d", h=self.num_heads)
        k_j = rearrange(k_j, "e (h d) -> e h d", h=self.num_heads)
        v_j = rearrange(v_j, "e (h d) -> e h d", h=self.num_heads)
        edge_emb = rearrange(edge_emb, "e (h d) -> e h d", h=self.num_heads)

        # Compute attention scores with edge modulation
        attn = (q_i * k_j * edge_emb).sum(dim=-1) / (self.head_dim ** 0.5)

        # Softmax over neighbors
        attn = softmax(attn, index)
        attn = self.drop(attn)

        # Apply attention to values
        msg = attn.unsqueeze(-1) * v_j

        if self.concat:
            msg = rearrange(msg, "e h d -> e (h d)")
        else:
            msg = msg.mean(dim=1)

        return msg


def global_mean_pool(x: Tensor, batch: Tensor) -> Tensor:
    """
    Global mean pooling for graph-level representation.

    Args:
        x: Node features (N, D)
        batch: Batch assignment (N,)

    Returns:
        Graph-level features (B, D)
    """
    # Count nodes per graph
    num_graphs = batch.max().item() + 1
    out = torch.zeros(num_graphs, x.size(-1), device=x.device, dtype=x.dtype)

    # Sum node features per graph
    out.scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)

    # Divide by count
    counts = torch.bincount(batch, minlength=num_graphs).unsqueeze(-1).float()
    out = out / counts.clamp(min=1)

    return out


def global_add_pool(x: Tensor, batch: Tensor) -> Tensor:
    """Global sum pooling for graph-level representation."""
    num_graphs = batch.max().item() + 1
    out = torch.zeros(num_graphs, x.size(-1), device=x.device, dtype=x.dtype)
    out.scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)
    return out


def global_max_pool(x: Tensor, batch: Tensor) -> Tensor:
    """Global max pooling for graph-level representation."""
    num_graphs = batch.max().item() + 1
    out = torch.full((num_graphs, x.size(-1)), float('-inf'), device=x.device, dtype=x.dtype)
    out.scatter_reduce_(0, batch.unsqueeze(-1).expand_as(x), x, reduce="amax")
    return out
