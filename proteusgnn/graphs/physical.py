"""
Physical-Energetic Graph Construction using Knowledge-based Potentials (KORP).

Constructs protein graphs based on inter-residue interaction energies derived from
statistical potentials. Edges connect residue pairs with favorable interaction energies
below a threshold, capturing stable structural motifs and long-range contacts.
"""

from __future__ import annotations

import math
from typing import Tuple, Optional

import numpy as np
import torch
from torch import Tensor


# Standard amino acid 3-letter to index mapping
AA_TO_IDX = {
    "ALA": 0, "ARG": 1, "ASN": 2, "ASP": 3, "CYS": 4,
    "GLN": 5, "GLU": 6, "GLY": 7, "HIS": 8, "ILE": 9,
    "LEU": 10, "LYS": 11, "MET": 12, "PHE": 13, "PRO": 14,
    "SER": 15, "THR": 16, "TRP": 17, "TYR": 18, "VAL": 19,
}

# Gas constant * Temperature (kcal/mol at 300K)
RT = 0.5961  # R = 1.987e-3 kcal/(mol*K), T = 300K


class PhysicalEnergeticGraph:
    """
    Construct protein graphs based on KORP-style knowledge-based potentials.

    The potential considers:
    - Distance between Calpha atoms
    - Angular orientation of residue pairs in local reference frames
    - Torsional angles between residue orientations

    Edges are formed between residue pairs with interaction energy <= threshold.
    """

    def __init__(
        self,
        energy_threshold: float = -1.0,
        distance_cutoff: float = 15.0,
        smoothing_constant: float = 1e-6,
    ):
        """
        Args:
            energy_threshold: Maximum energy for edge creation (default: -1.0 kcal/mol)
            distance_cutoff: Maximum distance to consider (Angstroms)
            smoothing_constant: Stabilization for low-count statistics
        """
        self.energy_threshold = energy_threshold
        self.distance_cutoff = distance_cutoff
        self.smoothing_constant = smoothing_constant

        # Initialize statistical potential lookup (simplified model)
        self._init_potential_lookup()

    def _init_potential_lookup(self) -> None:
        """Initialize the knowledge-based potential lookup tables."""
        # Distance bins: 0-15A in 0.5A increments
        self.distance_bins = np.arange(0, self.distance_cutoff + 0.5, 0.5)
        self.n_dist_bins = len(self.distance_bins) - 1

        # Angular bins for theta and phi (polar coordinates)
        self.angle_bins = np.linspace(0, np.pi, 13)  # 12 bins
        self.n_angle_bins = len(self.angle_bins) - 1

        # Torsion bins for omega
        self.torsion_bins = np.linspace(-np.pi, np.pi, 13)
        self.n_torsion_bins = len(self.torsion_bins) - 1

        # Pre-computed reference potential based on distance distribution
        # Using a simplified model based on ideal gas reference state
        self.reference_potential = self._compute_reference_potential()

        # Amino acid pair preferences (learned from PDB statistics)
        # This is a simplified version - full KORP uses extensive PDB statistics
        self.aa_pair_preferences = self._compute_aa_preferences()

    def _compute_reference_potential(self) -> np.ndarray:
        """Compute reference state potential (distance-dependent)."""
        # Reference probability based on shell volume: P(r) ~ r^2
        r_centers = (self.distance_bins[:-1] + self.distance_bins[1:]) / 2
        ref = r_centers ** 2
        ref = ref / ref.sum()
        return ref

    def _compute_aa_preferences(self) -> np.ndarray:
        """
        Compute amino acid pair preferences.

        Based on observed contact frequencies in protein structures.
        Hydrophobic residues prefer other hydrophobic residues, etc.
        """
        n_aa = 20
        preferences = np.zeros((n_aa, n_aa))

        # Hydrophobic residues
        hydrophobic = [0, 9, 10, 12, 13, 17, 18, 19]  # ALA, ILE, LEU, MET, PHE, TRP, TYR, VAL
        # Charged residues
        positive = [1, 11]  # ARG, LYS
        negative = [3, 6]   # ASP, GLU
        # Polar residues
        polar = [2, 5, 8, 15, 16]  # ASN, GLN, HIS, SER, THR

        # Set preferences based on physicochemical properties
        for i in range(n_aa):
            for j in range(n_aa):
                # Hydrophobic effect - hydrophobic residues prefer each other
                if i in hydrophobic and j in hydrophobic:
                    preferences[i, j] = -0.8
                # Electrostatic attractions
                elif (i in positive and j in negative) or (i in negative and j in positive):
                    preferences[i, j] = -1.2
                # Electrostatic repulsions
                elif (i in positive and j in positive) or (i in negative and j in negative):
                    preferences[i, j] = 0.5
                # Hydrogen bonding potential
                elif (i in polar and j in polar):
                    preferences[i, j] = -0.4
                # CYS-CYS disulfide potential
                elif i == 4 and j == 4:
                    preferences[i, j] = -2.0
                else:
                    preferences[i, j] = 0.0

        return preferences

    def _compute_local_frame(
        self,
        ca_coord: np.ndarray,
        c_coord: np.ndarray,
        n_coord: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute local 3D reference frame for a residue.

        Based on backbone atoms: Calpha, C (carbonyl), N
        """
        # Vectors from Calpha
        r_c_ca = c_coord - ca_coord
        r_n_ca = n_coord - ca_coord

        # Vz = (r_C_Ca + r_N_Ca) / |r_C_Ca + r_N_Ca|
        vz = r_c_ca + r_n_ca
        vz = vz / (np.linalg.norm(vz) + 1e-8)

        # Vy = (Vz x r_N_Ca) / |Vz x r_N_Ca|
        vy = np.cross(vz, r_n_ca)
        vy = vy / (np.linalg.norm(vy) + 1e-8)

        # Vx = Vy x Vz
        vx = np.cross(vy, vz)
        vx = vx / (np.linalg.norm(vx) + 1e-8)

        return vx, vy, vz

    def _compute_angular_params(
        self,
        r_ij: np.ndarray,
        frame_i: Tuple[np.ndarray, np.ndarray, np.ndarray],
        frame_j: Tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> Tuple[float, float, float, float, float]:
        """
        Compute angular parameters for residue pair in local frames.

        Returns:
            theta_i, phi_i: Polar coordinates of r_ij in frame_i
            theta_j, phi_j: Polar coordinates of -r_ij in frame_j
            omega: Torsion angle between Vz_i and Vz_j along r_ij
        """
        vx_i, vy_i, vz_i = frame_i
        vx_j, vy_j, vz_j = frame_j

        r_norm = r_ij / (np.linalg.norm(r_ij) + 1e-8)

        # Polar coordinates in frame i
        cos_theta_i = np.clip(np.dot(r_norm, vz_i), -1, 1)
        theta_i = np.arccos(cos_theta_i)

        proj_xy_i = r_norm - cos_theta_i * vz_i
        proj_xy_i_norm = np.linalg.norm(proj_xy_i)
        if proj_xy_i_norm > 1e-8:
            proj_xy_i = proj_xy_i / proj_xy_i_norm
            phi_i = np.arctan2(np.dot(proj_xy_i, vy_i), np.dot(proj_xy_i, vx_i))
        else:
            phi_i = 0.0

        # Polar coordinates in frame j (using -r_ij)
        r_ji = -r_norm
        cos_theta_j = np.clip(np.dot(r_ji, vz_j), -1, 1)
        theta_j = np.arccos(cos_theta_j)

        proj_xy_j = r_ji - cos_theta_j * vz_j
        proj_xy_j_norm = np.linalg.norm(proj_xy_j)
        if proj_xy_j_norm > 1e-8:
            proj_xy_j = proj_xy_j / proj_xy_j_norm
            phi_j = np.arctan2(np.dot(proj_xy_j, vy_j), np.dot(proj_xy_j, vx_j))
        else:
            phi_j = 0.0

        # Torsion angle omega (simplified)
        omega = np.arctan2(
            np.dot(np.cross(vz_i, r_norm), vz_j),
            np.dot(vz_i, vz_j) - np.dot(vz_i, r_norm) * np.dot(r_norm, vz_j)
        )

        return theta_i, phi_i, theta_j, phi_j, omega

    def compute_pairwise_energy(
        self,
        distance: float,
        aa_type_i: int,
        aa_type_j: int,
        theta_i: float = 0.0,
        phi_i: float = 0.0,
        theta_j: float = 0.0,
        phi_j: float = 0.0,
        omega: float = 0.0,
    ) -> float:
        """
        Compute KORP-style pairwise potential energy.

        E = -RT * ln(P_obs / P_ref)
        """
        if distance > self.distance_cutoff or distance < 2.0:
            return 0.0

        # Distance contribution
        dist_bin = int((distance - 2.0) / 0.5)
        dist_bin = min(dist_bin, self.n_dist_bins - 1)

        # Get reference probability for this distance
        p_ref = self.reference_potential[dist_bin] + self.smoothing_constant

        # Observed probability combines distance and orientation
        # Simplified model: higher probability at optimal orientations
        angle_factor = 0.5 * (1 + np.cos(theta_i) * np.cos(theta_j))

        # Amino acid pair preference
        aa_pref = self.aa_pair_preferences[aa_type_i, aa_type_j]

        # Combined observed probability (simplified)
        p_obs = p_ref * (1 + angle_factor) * np.exp(-aa_pref / RT)
        p_obs = max(p_obs, self.smoothing_constant)

        # Energy from inverse Boltzmann
        energy = -RT * np.log(p_obs / p_ref) + aa_pref

        return energy

    def construct(
        self,
        ca_coords: np.ndarray,
        c_coords: Optional[np.ndarray] = None,
        n_coords: Optional[np.ndarray] = None,
        residue_types: Optional[np.ndarray] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Construct physical-energetic graph from protein coordinates.

        Args:
            ca_coords: Calpha coordinates (N, 3)
            c_coords: Carbonyl carbon coordinates (N, 3), optional
            n_coords: Nitrogen coordinates (N, 3), optional
            residue_types: Amino acid type indices (N,), optional

        Returns:
            edge_index: Edge connectivity (2, E)
            edge_attr: Edge features including energy (E, D)
        """
        n_residues = len(ca_coords)

        # Default to glycine if types not provided
        if residue_types is None:
            residue_types = np.full(n_residues, 7)  # GLY

        # Generate placeholder backbone coords if not provided
        if c_coords is None or n_coords is None:
            # Estimate from sequence direction
            c_coords = np.zeros_like(ca_coords)
            n_coords = np.zeros_like(ca_coords)
            for i in range(n_residues):
                if i < n_residues - 1:
                    direction = ca_coords[i + 1] - ca_coords[i]
                else:
                    direction = ca_coords[i] - ca_coords[i - 1]
                direction = direction / (np.linalg.norm(direction) + 1e-8)
                c_coords[i] = ca_coords[i] + direction * 1.5
                n_coords[i] = ca_coords[i] - direction * 1.5

        # Compute local frames for each residue
        frames = []
        for i in range(n_residues):
            frame = self._compute_local_frame(ca_coords[i], c_coords[i], n_coords[i])
            frames.append(frame)

        # Find edges based on energy threshold
        edges_i = []
        edges_j = []
        edge_energies = []
        edge_distances = []

        for i in range(n_residues):
            for j in range(i + 1, n_residues):
                # Compute distance
                r_ij = ca_coords[j] - ca_coords[i]
                distance = np.linalg.norm(r_ij)

                if distance > self.distance_cutoff:
                    continue

                # Compute angular parameters
                theta_i, phi_i, theta_j, phi_j, omega = self._compute_angular_params(
                    r_ij, frames[i], frames[j]
                )

                # Compute energy
                energy = self.compute_pairwise_energy(
                    distance,
                    residue_types[i],
                    residue_types[j],
                    theta_i, phi_i, theta_j, phi_j, omega
                )

                # Add edge if energy below threshold
                if energy <= self.energy_threshold:
                    # Bidirectional edges
                    edges_i.extend([i, j])
                    edges_j.extend([j, i])
                    edge_energies.extend([energy, energy])
                    edge_distances.extend([distance, distance])

        if len(edges_i) == 0:
            # Fallback: add sequential edges if no energy-based edges found
            for i in range(n_residues - 1):
                edges_i.extend([i, i + 1])
                edges_j.extend([i + 1, i])
                edge_energies.extend([0.0, 0.0])
                dist = np.linalg.norm(ca_coords[i + 1] - ca_coords[i])
                edge_distances.extend([dist, dist])

        edge_index = torch.tensor([edges_i, edges_j], dtype=torch.long)

        # Edge features: [energy, distance, normalized_energy]
        edge_energies = np.array(edge_energies)
        edge_distances = np.array(edge_distances)

        # Normalize energy to [0, 1] range
        e_min, e_max = edge_energies.min(), edge_energies.max()
        if e_max > e_min:
            norm_energies = (edge_energies - e_min) / (e_max - e_min)
        else:
            norm_energies = np.zeros_like(edge_energies)

        edge_attr = torch.tensor(
            np.stack([edge_energies, edge_distances, norm_energies], axis=1),
            dtype=torch.float32
        )

        return edge_index, edge_attr
