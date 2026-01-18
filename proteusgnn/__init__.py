"""
ProteusGNN: Adaptive Multi-Perspective Protein Graphs with Expert-Routed Fusion
"""

__version__ = "0.1.0"

from proteusgnn.models.proteusgnn import ProteusGNN
from proteusgnn.graphs.builder import MultiPerspectiveGraphBuilder

__all__ = ["ProteusGNN", "MultiPerspectiveGraphBuilder", "__version__"]
