"""
Multi-Perspective Graph Builder.

Combines Physical-Energetic, Chemical-Functional, and Geometric-Structural
perspectives into a unified multi-view protein graph representation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from proteusgnn.graphs.physical import PhysicalEnergeticGraph
from proteusgnn.graphs.chemical import ChemicalFunctionalGraph
from proteusgnn.graphs.geometric import GeometricStructuralGraph


@dataclass
class ProteinGraph:
    """Container for multi-perspective protein graph data."""

    # Node features
    node_features: Tensor  # (N, D_node)
    num_nodes: int

    # Coordinates
    coords: Tensor  # (N, 3)

    # Per-perspective graphs
    physical_edge_index: Tensor  # (2, E_phy)
    physical_edge_attr: Tensor   # (E_phy, D_phy)

    chemical_edge_index: Tensor  # (2, E_chem)
    chemical_edge_attr: Tensor   # (E_chem, D_chem)

    geometric_edge_index: Tensor  # (2, E_geo)
    geometric_edge_attr: Tensor   # (E_geo, D_geo)

    # Optional metadata
    residue_types: Optional[Tensor] = None
    chi_angles: Optional[Tensor] = None
    sequence: Optional[str] = None
    protein_id: Optional[str] = None

    # Labels (for supervised learning)
    label: Optional[Tensor] = None

    def to(self, device: torch.device) -> "ProteinGraph":
        """Move all tensors to specified device."""
        return ProteinGraph(
            node_features=self.node_features.to(device),
            num_nodes=self.num_nodes,
            coords=self.coords.to(device),
            physical_edge_index=self.physical_edge_index.to(device),
            physical_edge_attr=self.physical_edge_attr.to(device),
            chemical_edge_index=self.chemical_edge_index.to(device),
            chemical_edge_attr=self.chemical_edge_attr.to(device),
            geometric_edge_index=self.geometric_edge_index.to(device),
            geometric_edge_attr=self.geometric_edge_attr.to(device),
            residue_types=self.residue_types.to(device) if self.residue_types is not None else None,
            chi_angles=self.chi_angles.to(device) if self.chi_angles is not None else None,
            sequence=self.sequence,
            protein_id=self.protein_id,
            label=self.label.to(device) if self.label is not None else None,
        )


@dataclass
class MultiPerspectiveGraphConfig:
    """Configuration for multi-perspective graph construction."""

    # Physical-energetic perspective
    energy_threshold: float = -1.0
    energy_distance_cutoff: float = 15.0

    # Chemical-functional perspective
    chemical_embedding_dim: int = 64
    chemical_hidden_dim: int = 128
    chemical_top_k: int = 20

    # Geometric-structural perspective
    geometric_method: str = "radius"
    geometric_radius: float = 8.0
    geometric_k_neighbors: int = 10

    # Node features
    node_feature_dim: int = 128


class MultiPerspectiveGraphBuilder(nn.Module):
    """
    Build multi-perspective protein graphs from structural data.

    Constructs three complementary graph views:
    1. Physical-Energetic: Based on KORP knowledge-based potentials
    2. Chemical-Functional: Based on residue chemical similarity
    3. Geometric-Structural: Based on spatial proximity
    """

    def __init__(self, config: Optional[MultiPerspectiveGraphConfig] = None):
        """
        Args:
            config: Configuration for graph construction
        """
        super().__init__()

        self.config = config or MultiPerspectiveGraphConfig()

        # Initialize perspective-specific builders
        self.physical_builder = PhysicalEnergeticGraph(
            energy_threshold=self.config.energy_threshold,
            distance_cutoff=self.config.energy_distance_cutoff,
        )

        self.chemical_builder = ChemicalFunctionalGraph(
            embedding_dim=self.config.chemical_embedding_dim,
            hidden_dim=self.config.chemical_hidden_dim,
            top_k=self.config.chemical_top_k,
        )

        self.geometric_builder = GeometricStructuralGraph(
            method=self.config.geometric_method,
            radius=self.config.geometric_radius,
            k_neighbors=self.config.geometric_k_neighbors,
        )

        # Node feature encoder
        self.residue_embedding = nn.Embedding(20, self.config.node_feature_dim // 2)
        self.position_encoder = nn.Linear(3, self.config.node_feature_dim // 2)

        # Feature normalization
        self.node_norm = nn.LayerNorm(self.config.node_feature_dim)

    @torch.no_grad()
    def encode_node_features(
        self,
        residue_types: Tensor,
        coords: Tensor,
    ) -> Tensor:
        """
        Encode node features from residue types and coordinates.

        Note: This method runs without gradients to allow caching in datasets.

        Args:
            residue_types: Amino acid type indices (N,)
            coords: Calpha coordinates (N, 3)

        Returns:
            Node features (N, D)
        """
        # Residue type embedding
        type_features = self.residue_embedding(residue_types)

        # Position encoding (relative to centroid)
        centered_coords = coords - coords.mean(dim=0, keepdim=True)
        pos_features = self.position_encoder(centered_coords)

        # Combine features
        node_features = torch.cat([type_features, pos_features], dim=-1)
        node_features = self.node_norm(node_features)

        return node_features

    def build(
        self,
        coords: np.ndarray,
        residue_types: np.ndarray,
        c_coords: Optional[np.ndarray] = None,
        n_coords: Optional[np.ndarray] = None,
        chi_angles: Optional[np.ndarray] = None,
        sequence: Optional[str] = None,
        protein_id: Optional[str] = None,
        label: Optional[np.ndarray] = None,
    ) -> ProteinGraph:
        """
        Build multi-perspective protein graph.

        Args:
            coords: Calpha coordinates (N, 3)
            residue_types: Amino acid type indices (N,)
            c_coords: Carbonyl carbon coordinates (N, 3), optional
            n_coords: Nitrogen coordinates (N, 3), optional
            chi_angles: Side-chain torsion angles (N, 4), optional
            sequence: Amino acid sequence string, optional
            protein_id: Protein identifier, optional
            label: Task labels, optional

        Returns:
            ProteinGraph containing all perspectives
        """
        n_residues = len(coords)

        # Convert to tensors
        coords_tensor = torch.tensor(coords, dtype=torch.float32)
        residue_types_tensor = torch.tensor(residue_types, dtype=torch.long)

        chi_angles_tensor = None
        if chi_angles is not None:
            chi_angles_tensor = torch.tensor(chi_angles, dtype=torch.float32)

        # 1. Build Physical-Energetic Graph
        physical_edge_index, physical_edge_attr = self.physical_builder.construct(
            ca_coords=coords,
            c_coords=c_coords,
            n_coords=n_coords,
            residue_types=residue_types,
        )

        # 2. Build Chemical-Functional Graph
        chemical_edge_index, chemical_edge_attr = self.chemical_builder.construct(
            residue_types=residue_types_tensor,
            chi_angles=chi_angles_tensor,
        )

        # 3. Build Geometric-Structural Graph
        geometric_edge_index, geometric_edge_attr = self.geometric_builder.construct(
            coords=coords,
        )

        # 4. Encode node features
        node_features = self.encode_node_features(residue_types_tensor, coords_tensor)

        # 5. Prepare label
        label_tensor = None
        if label is not None:
            label_tensor = torch.tensor(label)

        return ProteinGraph(
            node_features=node_features,
            num_nodes=n_residues,
            coords=coords_tensor,
            physical_edge_index=physical_edge_index,
            physical_edge_attr=physical_edge_attr,
            chemical_edge_index=chemical_edge_index,
            chemical_edge_attr=chemical_edge_attr,
            geometric_edge_index=geometric_edge_index,
            geometric_edge_attr=geometric_edge_attr,
            residue_types=residue_types_tensor,
            chi_angles=chi_angles_tensor,
            sequence=sequence,
            protein_id=protein_id,
            label=label_tensor,
        )

    def forward(
        self,
        coords: Tensor,
        residue_types: Tensor,
        chi_angles: Optional[Tensor] = None,
    ) -> Dict[str, Tuple[Tensor, Tensor]]:
        """
        Forward pass for batched graph construction.

        Args:
            coords: Coordinates (N, 3)
            residue_types: Amino acid types (N,)
            chi_angles: Torsion angles (N, 4), optional

        Returns:
            Dictionary with edge_index and edge_attr for each perspective
        """
        # This is a simplified forward for differentiable components
        chemical_edge_index, chemical_edge_attr = self.chemical_builder.construct(
            residue_types=residue_types,
            chi_angles=chi_angles,
        )

        return {
            "chemical": (chemical_edge_index, chemical_edge_attr),
        }


def collate_protein_graphs(graphs: List[ProteinGraph]) -> Dict[str, Any]:
    """
    Collate multiple ProteinGraph objects into a batched representation.

    Args:
        graphs: List of ProteinGraph objects

    Returns:
        Batched dictionary suitable for model input
    """
    batch_size = len(graphs)

    # Compute node offsets for batching
    node_counts = [g.num_nodes for g in graphs]
    node_offsets = [0] + list(np.cumsum(node_counts[:-1]))
    total_nodes = sum(node_counts)

    # Batch node features
    node_features = torch.cat([g.node_features for g in graphs], dim=0)
    coords = torch.cat([g.coords for g in graphs], dim=0)

    # Batch each perspective's edges with offset adjustment
    def batch_edges(edge_indices, edge_attrs, offsets):
        batched_indices = []
        batched_attrs = []
        for idx, (ei, ea, offset) in enumerate(zip(edge_indices, edge_attrs, offsets)):
            batched_indices.append(ei + offset)
            batched_attrs.append(ea)
        return torch.cat(batched_indices, dim=1), torch.cat(batched_attrs, dim=0)

    physical_edge_index, physical_edge_attr = batch_edges(
        [g.physical_edge_index for g in graphs],
        [g.physical_edge_attr for g in graphs],
        node_offsets,
    )

    chemical_edge_index, chemical_edge_attr = batch_edges(
        [g.chemical_edge_index for g in graphs],
        [g.chemical_edge_attr for g in graphs],
        node_offsets,
    )

    geometric_edge_index, geometric_edge_attr = batch_edges(
        [g.geometric_edge_index for g in graphs],
        [g.geometric_edge_attr for g in graphs],
        node_offsets,
    )

    # Create batch assignment tensor
    batch = torch.cat([
        torch.full((n,), i, dtype=torch.long)
        for i, n in enumerate(node_counts)
    ])

    # Batch labels if present
    labels = None
    if graphs[0].label is not None:
        labels = torch.stack([g.label for g in graphs])

    # Batch residue types
    residue_types = torch.cat([g.residue_types for g in graphs])

    return {
        "node_features": node_features,
        "coords": coords,
        "batch": batch,
        "num_graphs": batch_size,
        "physical_edge_index": physical_edge_index,
        "physical_edge_attr": physical_edge_attr,
        "chemical_edge_index": chemical_edge_index,
        "chemical_edge_attr": chemical_edge_attr,
        "geometric_edge_index": geometric_edge_index,
        "geometric_edge_attr": geometric_edge_attr,
        "residue_types": residue_types,
        "labels": labels,
    }
