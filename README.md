<p align="center">
  <img src="assets/logo.svg" alt="ProteusGNN Logo" width="700"/>
</p>

<p align="center">
  <a href="#installation"><img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python"/></a>
  <a href="#license"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg" alt="PyTorch"/></a>
</p>

## Overview

**ProteusGNN** is a multi-perspective graph neural network framework for protein representation learning. It constructs protein graphs from three complementary perspectives and uses a Mixture of Experts (MoE) module to adaptively fuse them.

### Key Features

- **Multi-Perspective Graphs**: Captures protein properties through Physical-Energetic, Chemical-Functional, and Geometric-Structural views
- **Expert-Routed Fusion**: MoE module learns perspective-specific and cross-perspective interactions
- **Edge-Aware GCN**: Message passing that incorporates rich edge features
- **Modular Design**: Easy to extend with custom perspectives or expert architectures

### Architecture

```
                    +------------------+
                    |  Protein Structure|
                    +--------+---------+
                             |
         +-------------------+-------------------+
         |                   |                   |
    +----v----+        +-----v-----+       +-----v-----+
    | Physical |        | Chemical  |       | Geometric |
    |  Graph   |        |   Graph   |       |   Graph   |
    +----+----+        +-----+-----+       +-----+-----+
         |                   |                   |
    +----v----+        +-----v-----+       +-----v-----+
    |   GNN   |        |    GNN    |       |    GNN    |
    | Encoder |        |  Encoder  |       |  Encoder  |
    +----+----+        +-----+-----+       +-----+-----+
         |                   |                   |
         +-------------------+-------------------+
                             |
                    +--------v--------+
                    |  Mixture of     |
                    |    Experts      |
                    +--------+--------+
                             |
                    +--------v--------+
                    |   Classifier    |
                    +-----------------+
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ProteusGNN.git
cd ProteusGNN

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

### Requirements

- Python 3.9+
- PyTorch 2.0+
- PyTorch Geometric 2.4+
- NumPy, SciPy, BioPython
- See `requirements.txt` for full list

## Quick Start

### Demo

Run the demo to see ProteusGNN in action:

```bash
python demo.py
```

### Training

Train on synthetic data (no external data required):

```bash
python train.py --synthetic --num-classes 10 --epochs 50 --batch-size 32
```

Train on your data:

```bash
python train.py \
    --data-dir ./data/fold \
    --task fold \
    --task-type single_label \
    --num-classes 195 \
    --epochs 100 \
    --batch-size 32
```

### Using the Library

```python
import torch
from proteusgnn import ProteusGNN, MultiPerspectiveGraphBuilder
from proteusgnn.data.features import generate_synthetic_protein

# Generate a synthetic protein
protein = generate_synthetic_protein(length=100)

# Build multi-perspective graph
builder = MultiPerspectiveGraphBuilder()
graph = builder.build(
    coords=protein["ca_coords"],
    residue_types=protein["residue_types"],
)

# Create model
model = ProteusGNN()

# Forward pass (single protein)
batch = torch.zeros(graph.num_nodes, dtype=torch.long)
output = model(
    node_features=graph.node_features,
    physical_edge_index=graph.physical_edge_index,
    physical_edge_attr=graph.physical_edge_attr,
    chemical_edge_index=graph.chemical_edge_index,
    chemical_edge_attr=graph.chemical_edge_attr,
    geometric_edge_index=graph.geometric_edge_index,
    geometric_edge_attr=graph.geometric_edge_attr,
    batch=batch,
)

print(f"Predictions: {output['logits'].shape}")
```

## Graph Perspectives

### Physical-Energetic

Based on knowledge-based statistical potentials (KORP-style). Connects residues with favorable interaction energies, capturing:
- Stable structural motifs
- Long-range contacts
- Hydrophobic interactions

### Chemical-Functional

Based on amino acid similarity using type and side-chain conformation. Connects residues with similar chemical properties, capturing:
- Functional similarity
- Catalytic site patterns
- Biochemical roles

### Geometric-Structural

Based on spatial proximity (radius-based). Connects nearby residues, capturing:
- Local structural context
- 3D spatial relationships
- Folding topology

## Model Configuration

```python
from proteusgnn.models.proteusgnn import ProteusGNNConfig

config = ProteusGNNConfig(
    # Node features
    node_input_dim=128,
    node_hidden_dim=256,
    node_output_dim=256,

    # GNN
    num_gnn_layers=3,
    gnn_dropout=0.1,

    # MoE
    num_experts=10,
    num_selected_experts=4,
    load_balance_weight=0.01,

    # Task
    num_classes=10,
    task_type="single_label",  # or "multi_label"
    aux_loss_weight=0.1,
)
```

## Results

Evaluation on synthetic benchmark (1000 train, 200 val, 200 test samples):

| Metric | Value |
|--------|-------|
| Accuracy | 0.87 |
| Top-3 Acc | 0.96 |
| Macro F1 | 0.85 |

Expert specialization analysis shows:
- **Generalist experts**: Shared across all perspectives
- **Collaborative experts**: Active for specific perspective pairs
- **Specialist experts**: Dedicated to single perspectives

## Project Structure

```
ProteusGNN/
├── proteusgnn/
│   ├── models/
│   │   ├── encoder.py      # Edge-aware GCN
│   │   ├── moe.py          # Mixture of Experts
│   │   └── proteusgnn.py   # Main model
│   ├── graphs/
│   │   ├── physical.py     # KORP-based graph
│   │   ├── chemical.py     # Chemical similarity graph
│   │   ├── geometric.py    # Radius-based graph
│   │   └── builder.py      # Multi-perspective builder
│   ├── data/
│   │   ├── datasets.py     # Dataset classes
│   │   └── features.py     # Feature extraction
│   └── utils/
│       ├── metrics.py      # Evaluation metrics
│       └── visualization.py
├── train.py                # Training script
├── demo.py                 # Demo script
├── requirements.txt
└── README.md
```

## Extending ProteusGNN

### Adding a New Perspective

1. Create a new graph builder in `proteusgnn/graphs/`:

```python
class MyPerspectiveGraph:
    def construct(self, coords, residue_types):
        # Build edges based on your criteria
        edge_index = ...
        edge_attr = ...
        return edge_index, edge_attr
```

2. Register it in `MultiPerspectiveGraphBuilder`

3. Add corresponding encoder in the model

### Custom Expert Architecture

```python
from proteusgnn.models.moe import Expert

class MyExpert(Expert):
    def __init__(self, input_dim, output_dim):
        super().__init__(input_dim, input_dim, output_dim)
        # Add custom layers
```

## License

MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgments

This implementation builds on concepts from:
- Graph Neural Networks for molecular property prediction
- Mixture of Experts for multi-task learning
- Knowledge-based potentials for protein modeling
