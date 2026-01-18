"""
Geometric-Structural Graph Construction.

Constructs protein graphs based on spatial proximity of residues.
Edges connect residues within a specified radius, capturing local
structural context essential for protein function.
"""

from __future__ import annotations

from typing import Tuple, Optional, Literal

import numpy as np
import torch
from torch import Tensor
from scipy.spatial import KDTree, Delaunay


class GeometricStructuralGraph:
    """
    Construct protein graphs based on geometric proximity.

    Supports multiple construction methods:
    - Radius-based: Connect residues within a distance threshold
    - KNN: Connect each residue to its k-nearest neighbors
    - Delaunay: Use Delaunay triangulation for edge connectivity
    """

    def __init__(
        self,
        method: Literal["radius", "knn", "delaunay"] = "radius",
        radius: float = 8.0,
        k_neighbors: int = 10,
        include_sequential: bool = True,
        max_seq_distance: int = 3,
    ):
        """
        Args:
            method: Graph construction method
            radius: Distance threshold for radius-based method (Angstroms)
            k_neighbors: Number of neighbors for KNN method
            include_sequential: Whether to include sequential edges
            max_seq_distance: Maximum sequence distance for sequential edges
        """
        self.method = method
        self.radius = radius
        self.k_neighbors = k_neighbors
        self.include_sequential = include_sequential
        self.max_seq_distance = max_seq_distance

    def _compute_distances(self, coords: np.ndarray) -> np.ndarray:
        """Compute pairwise Euclidean distance matrix."""
        diff = coords[:, None, :] - coords[None, :, :]
        return np.sqrt(np.sum(diff ** 2, axis=-1))

    def _compute_relative_positions(
        self,
        coords: np.ndarray,
        edge_index: np.ndarray,
    ) -> np.ndarray:
        """
        Compute relative position features for edges.

        Returns:
            Edge features including distance, direction, and local coords
        """
        src, dst = edge_index

        # Relative position vectors
        rel_pos = coords[dst] - coords[src]  # (E, 3)

        # Distances
        distances = np.linalg.norm(rel_pos, axis=-1, keepdims=True)  # (E, 1)

        # Normalized direction
        direction = rel_pos / (distances + 1e-8)  # (E, 3)

        # Sequence separation
        seq_sep = np.abs(dst - src).astype(np.float32).reshape(-1, 1)
        seq_sep = np.minimum(seq_sep, 32.0) / 32.0  # Normalize

        return np.concatenate([distances, direction, seq_sep], axis=-1)  # (E, 5)

    def _radius_graph(
        self,
        coords: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Construct radius-based graph."""
        n_residues = len(coords)

        # Use KDTree for efficient neighbor search
        tree = KDTree(coords)
        pairs = tree.query_pairs(self.radius)

        edges_i = []
        edges_j = []

        for i, j in pairs:
            # Bidirectional edges
            edges_i.extend([i, j])
            edges_j.extend([j, i])

        edge_index = np.array([edges_i, edges_j])
        return edge_index

    def _knn_graph(
        self,
        coords: np.ndarray,
    ) -> np.ndarray:
        """Construct KNN-based graph."""
        n_residues = len(coords)
        k = min(self.k_neighbors, n_residues - 1)

        # Use KDTree for efficient KNN search
        tree = KDTree(coords)
        _, indices = tree.query(coords, k=k + 1)  # +1 to exclude self

        edges_i = []
        edges_j = []

        for i in range(n_residues):
            for j in indices[i, 1:]:  # Skip self (index 0)
                edges_i.append(i)
                edges_j.append(j)

        edge_index = np.array([edges_i, edges_j])
        return edge_index

    def _delaunay_graph(
        self,
        coords: np.ndarray,
    ) -> np.ndarray:
        """Construct Delaunay triangulation-based graph."""
        n_residues = len(coords)

        if n_residues < 4:
            # Fallback to fully connected for small graphs
            edges_i = []
            edges_j = []
            for i in range(n_residues):
                for j in range(n_residues):
                    if i != j:
                        edges_i.append(i)
                        edges_j.append(j)
            return np.array([edges_i, edges_j])

        try:
            tri = Delaunay(coords)
            edges_set = set()

            for simplex in tri.simplices:
                for i in range(4):
                    for j in range(i + 1, 4):
                        edge = (simplex[i], simplex[j])
                        edges_set.add(edge)
                        edges_set.add((edge[1], edge[0]))  # Bidirectional

            edges_i = [e[0] for e in edges_set]
            edges_j = [e[1] for e in edges_set]

            return np.array([edges_i, edges_j])

        except Exception:
            # Fallback to KNN if Delaunay fails
            return self._knn_graph(coords)

    def _add_sequential_edges(
        self,
        edge_index: np.ndarray,
        n_residues: int,
    ) -> np.ndarray:
        """Add sequential connectivity edges."""
        existing_edges = set(zip(edge_index[0], edge_index[1]))

        new_edges_i = list(edge_index[0])
        new_edges_j = list(edge_index[1])

        for i in range(n_residues):
            for offset in range(1, self.max_seq_distance + 1):
                j = i + offset
                if j < n_residues:
                    if (i, j) not in existing_edges:
                        new_edges_i.extend([i, j])
                        new_edges_j.extend([j, i])

        return np.array([new_edges_i, new_edges_j])

    def construct(
        self,
        coords: np.ndarray,
        return_features: bool = True,
    ) -> Tuple[Tensor, Tensor]:
        """
        Construct geometric-structural graph from coordinates.

        Args:
            coords: Calpha coordinates (N, 3)
            return_features: Whether to compute edge features

        Returns:
            edge_index: Edge connectivity (2, E)
            edge_attr: Edge features (E, D)
        """
        n_residues = len(coords)

        if isinstance(coords, Tensor):
            coords = coords.numpy()

        # Construct graph based on method
        if self.method == "radius":
            edge_index = self._radius_graph(coords)
        elif self.method == "knn":
            edge_index = self._knn_graph(coords)
        elif self.method == "delaunay":
            edge_index = self._delaunay_graph(coords)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        # Add sequential edges if specified
        if self.include_sequential:
            edge_index = self._add_sequential_edges(edge_index, n_residues)

        # Handle empty graph
        if edge_index.shape[1] == 0:
            # Add sequential edges as fallback
            edges_i = []
            edges_j = []
            for i in range(n_residues - 1):
                edges_i.extend([i, i + 1])
                edges_j.extend([i + 1, i])
            edge_index = np.array([edges_i, edges_j])

        # Convert to tensor
        edge_index = torch.tensor(edge_index, dtype=torch.long)

        # Compute edge features
        if return_features:
            edge_attr = self._compute_relative_positions(coords, edge_index.numpy())
            edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
        else:
            edge_attr = torch.zeros(edge_index.shape[1], 1)

        return edge_index, edge_attr


def compute_rotationally_invariant_features(
    coords: np.ndarray,
    edge_index: np.ndarray,
    sequence_positions: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute rotationally invariant edge features.

    Features include:
    - Pairwise distances
    - Sequence separation
    - Local coordinate projections
    - Relative position in local frame

    Args:
        coords: Node coordinates (N, 3)
        edge_index: Edge connectivity (2, E)
        sequence_positions: Sequence indices (N,), optional

    Returns:
        Edge features (E, D)
    """
    src, dst = edge_index
    n_edges = len(src)

    # Relative position vectors
    rel_pos = coords[dst] - coords[src]

    # 1. Distances
    distances = np.linalg.norm(rel_pos, axis=-1, keepdims=True)

    # 2. Sequence separation
    if sequence_positions is not None:
        seq_sep = np.abs(sequence_positions[dst] - sequence_positions[src])
    else:
        seq_sep = np.abs(dst - src)
    seq_sep = seq_sep.astype(np.float32).reshape(-1, 1)
    seq_sep_normalized = np.minimum(seq_sep, 32.0) / 32.0

    # 3. Local coordinate system projections
    # Compute local frame for each node based on neighbors
    local_x = []
    local_y = []
    local_z = []

    for i in range(len(coords)):
        # Find neighbors
        neighbor_mask = src == i
        if neighbor_mask.sum() == 0:
            # No neighbors, use arbitrary frame
            local_x.append(np.array([1, 0, 0]))
            local_y.append(np.array([0, 1, 0]))
            local_z.append(np.array([0, 0, 1]))
            continue

        neighbor_pos = coords[dst[neighbor_mask]]
        center = coords[i]

        # PCA to find local axes
        centered = neighbor_pos - center
        if len(centered) < 2:
            local_x.append(np.array([1, 0, 0]))
            local_y.append(np.array([0, 1, 0]))
            local_z.append(np.array([0, 0, 1]))
            continue

        try:
            cov = np.cov(centered.T)
            if cov.ndim == 0:
                cov = np.array([[cov]])
            eigvals, eigvecs = np.linalg.eigh(cov)
            # Sort by eigenvalue (descending)
            idx = np.argsort(eigvals)[::-1]
            eigvecs = eigvecs[:, idx]

            local_x.append(eigvecs[:, 0])
            local_y.append(eigvecs[:, 1] if eigvecs.shape[1] > 1 else np.array([0, 1, 0]))
            local_z.append(eigvecs[:, 2] if eigvecs.shape[1] > 2 else np.array([0, 0, 1]))
        except Exception:
            local_x.append(np.array([1, 0, 0]))
            local_y.append(np.array([0, 1, 0]))
            local_z.append(np.array([0, 0, 1]))

    local_x = np.array(local_x)
    local_y = np.array(local_y)
    local_z = np.array(local_z)

    # Project relative positions onto local frames
    proj_x = np.sum(rel_pos * local_x[src], axis=-1, keepdims=True)
    proj_y = np.sum(rel_pos * local_y[src], axis=-1, keepdims=True)
    proj_z = np.sum(rel_pos * local_z[src], axis=-1, keepdims=True)

    # Normalize projections
    proj_norm = np.sqrt(proj_x**2 + proj_y**2 + proj_z**2 + 1e-8)
    proj_x_norm = proj_x / proj_norm
    proj_y_norm = proj_y / proj_norm
    proj_z_norm = proj_z / proj_norm

    # 4. Direction features (normalized relative position)
    direction = rel_pos / (distances + 1e-8)

    # Combine all features
    features = np.concatenate([
        distances,                  # (E, 1) - distance
        seq_sep_normalized,         # (E, 1) - sequence separation
        proj_x_norm,               # (E, 1) - local x projection
        proj_y_norm,               # (E, 1) - local y projection
        proj_z_norm,               # (E, 1) - local z projection
        direction,                  # (E, 3) - normalized direction
    ], axis=-1)

    return features
