"""
Chemical-Functional Graph Construction.

Constructs protein graphs based on chemical similarity between residues.
Residue embeddings combine amino acid type and side-chain conformation
(torsion angles), and edges connect residues with positive cosine similarity.
"""

from __future__ import annotations

from typing import Tuple, Optional
import math

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


# Amino acid properties for embedding initialization
# Format: (hydropathy, charge, polarity, size, aromaticity)
AA_PROPERTIES = {
    "ALA": (1.8, 0, 0, 0, 0),
    "ARG": (-4.5, 1, 1, 1, 0),
    "ASN": (-3.5, 0, 1, 0, 0),
    "ASP": (-3.5, -1, 1, 0, 0),
    "CYS": (2.5, 0, 0, 0, 0),
    "GLN": (-3.5, 0, 1, 1, 0),
    "GLU": (-3.5, -1, 1, 1, 0),
    "GLY": (-0.4, 0, 0, -1, 0),
    "HIS": (-3.2, 0.5, 1, 1, 1),
    "ILE": (4.5, 0, 0, 1, 0),
    "LEU": (3.8, 0, 0, 1, 0),
    "LYS": (-3.9, 1, 1, 1, 0),
    "MET": (1.9, 0, 0, 1, 0),
    "PHE": (2.8, 0, 0, 1, 1),
    "PRO": (-1.6, 0, 0, 0, 0),
    "SER": (-0.8, 0, 1, 0, 0),
    "THR": (-0.7, 0, 1, 0, 0),
    "TRP": (-0.9, 0, 0, 1, 1),
    "TYR": (-1.3, 0, 1, 1, 1),
    "VAL": (4.2, 0, 0, 0, 0),
}

AA_ORDER = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]


class ChemicalFunctionalGraph(nn.Module):
    """
    Construct protein graphs based on chemical-functional similarity.

    Uses learnable amino acid type embeddings combined with side-chain
    conformation encoding (torsion angles chi1-chi4) to compute residue
    similarities. Edges connect top-k most similar residues with positive
    cosine similarity.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        top_k: int = 20,
        learnable_embeddings: bool = True,
    ):
        """
        Args:
            embedding_dim: Dimension of amino acid type embeddings
            hidden_dim: Hidden dimension for FNN
            top_k: Number of nearest neighbors to consider
            learnable_embeddings: Whether to learn embeddings (else fixed)
        """
        super().__init__()

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.top_k = top_k
        self.learnable_embeddings = learnable_embeddings

        # Amino acid type embedding
        self.aa_embedding = nn.Embedding(20, embedding_dim)

        # Initialize with property-based embeddings
        if not learnable_embeddings:
            self._init_property_embeddings()

        # Side-chain torsion angle encoding: sin/cos for chi1-chi4 = 8 dims
        self.torsion_dim = 8
        self.torsion_projection = nn.Linear(self.torsion_dim, embedding_dim)

        # FNN to combine type and conformation embeddings
        self.fnn = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def _init_property_embeddings(self) -> None:
        """Initialize embeddings from amino acid properties."""
        property_matrix = torch.zeros(20, 5)
        for i, aa in enumerate(AA_ORDER):
            property_matrix[i] = torch.tensor(AA_PROPERTIES[aa])

        # Normalize properties
        property_matrix = (property_matrix - property_matrix.mean(0)) / (property_matrix.std(0) + 1e-8)

        # Project to embedding dim
        if self.embedding_dim > 5:
            # Repeat and add noise
            repeats = self.embedding_dim // 5 + 1
            expanded = property_matrix.repeat(1, repeats)[:, :self.embedding_dim]
            expanded = expanded + torch.randn_like(expanded) * 0.1
        else:
            expanded = property_matrix[:, :self.embedding_dim]

        self.aa_embedding.weight.data = expanded
        self.aa_embedding.weight.requires_grad = self.learnable_embeddings

    def encode_torsion_angles(
        self,
        chi_angles: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Encode side-chain torsion angles using sine-cosine encoding.

        Args:
            chi_angles: Torsion angles (N, 4) for chi1-chi4, in radians
                       Use NaN for undefined angles

        Returns:
            Encoded torsion features (N, torsion_dim)
        """
        if chi_angles is None:
            return torch.zeros(1, self.torsion_dim)

        n_residues = chi_angles.shape[0]
        torsion_encoding = torch.zeros(n_residues, self.torsion_dim)

        # Replace NaN with 0 (undefined angles)
        chi_angles = torch.nan_to_num(chi_angles, nan=0.0)

        # Sine-cosine encoding for each chi angle
        for i in range(4):
            torsion_encoding[:, i * 2] = torch.sin(chi_angles[:, i])
            torsion_encoding[:, i * 2 + 1] = torch.cos(chi_angles[:, i])

        return torsion_encoding

    def compute_residue_embeddings(
        self,
        residue_types: Tensor,
        chi_angles: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute chemical-functional embeddings for residues.

        Args:
            residue_types: Amino acid type indices (N,)
            chi_angles: Torsion angles (N, 4), optional

        Returns:
            Residue embeddings (N, embedding_dim)
        """
        n_residues = residue_types.shape[0]
        device = residue_types.device

        # Amino acid type embedding
        type_embedding = self.aa_embedding(residue_types)  # (N, embedding_dim)

        # Side-chain conformation embedding
        if chi_angles is not None:
            torsion_encoding = self.encode_torsion_angles(chi_angles).to(device)
            conformation_embedding = self.torsion_projection(torsion_encoding)
        else:
            conformation_embedding = torch.zeros(n_residues, self.embedding_dim, device=device)

        # Combine through FNN
        combined = torch.cat([type_embedding, conformation_embedding], dim=-1)
        residue_embedding = self.fnn(combined)

        return residue_embedding

    def compute_similarity_matrix(self, embeddings: Tensor) -> Tensor:
        """
        Compute pairwise cosine similarity matrix.

        Args:
            embeddings: Residue embeddings (N, D)

        Returns:
            Similarity matrix (N, N)
        """
        # Normalize embeddings
        embeddings_norm = embeddings / (embeddings.norm(dim=-1, keepdim=True) + 1e-8)

        # Compute cosine similarity
        similarity = torch.mm(embeddings_norm, embeddings_norm.t())

        return similarity

    @torch.no_grad()
    def construct(
        self,
        residue_types: Tensor,
        chi_angles: Optional[Tensor] = None,
        return_embeddings: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """
        Construct chemical-functional graph.

        Note: This method runs without gradients to allow caching in datasets.

        Args:
            residue_types: Amino acid type indices (N,)
            chi_angles: Torsion angles (N, 4), optional
            return_embeddings: Whether to return residue embeddings

        Returns:
            edge_index: Edge connectivity (2, E)
            edge_attr: Edge features including similarity (E, D)
            embeddings (optional): Residue embeddings (N, embedding_dim)
        """
        n_residues = residue_types.shape[0]

        # Compute residue embeddings
        embeddings = self.compute_residue_embeddings(residue_types, chi_angles)

        # Compute similarity matrix
        similarity = self.compute_similarity_matrix(embeddings)

        # Mask self-connections
        similarity.fill_diagonal_(-float('inf'))

        # Get top-k neighbors for each residue
        k = min(self.top_k, n_residues - 1)
        topk_values, topk_indices = torch.topk(similarity, k, dim=1)

        edges_i = []
        edges_j = []
        edge_similarities = []

        for i in range(n_residues):
            for j_idx in range(k):
                j = topk_indices[i, j_idx].item()
                sim = topk_values[i, j_idx].item()

                # Only add edge if similarity is positive
                if sim > 0:
                    edges_i.append(i)
                    edges_j.append(j)
                    edge_similarities.append(sim)

        if len(edges_i) == 0:
            # Fallback: add sequential edges
            for i in range(n_residues - 1):
                edges_i.extend([i, i + 1])
                edges_j.extend([i + 1, i])
                edge_similarities.extend([0.5, 0.5])

        edge_index = torch.tensor([edges_i, edges_j], dtype=torch.long)

        # Edge features: [similarity, normalized_rank]
        edge_similarities = torch.tensor(edge_similarities, dtype=torch.float32)

        # Compute edge ranks (position in top-k list)
        edge_ranks = []
        for idx, (i, j) in enumerate(zip(edges_i, edges_j)):
            rank = (topk_indices[i] == j).nonzero(as_tuple=True)[0]
            if len(rank) > 0:
                edge_ranks.append(rank[0].item() / k)
            else:
                edge_ranks.append(1.0)
        edge_ranks = torch.tensor(edge_ranks, dtype=torch.float32)

        edge_attr = torch.stack([edge_similarities, edge_ranks], dim=1)

        if return_embeddings:
            return edge_index, edge_attr, embeddings.detach()

        return edge_index, edge_attr

    def forward(
        self,
        residue_types: Tensor,
        chi_angles: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Forward pass returning graph and embeddings."""
        return self.construct(residue_types, chi_angles, return_embeddings=True)
