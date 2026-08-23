# Graph Neural Network for Molecular Property Prediction

![CI](https://github.com/AHS9877/gnn-molecular-property-prediction/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![License](https://img.shields.io/badge/license-MIT-green)

A Graph Convolutional Network (GCN), implemented **from scratch in PyTorch**
(no `torch_geometric` — the message-passing math is fully explicit), trained
to predict a molecular property from graph structure — the same task
formulation as MoleculeNet benchmarks such as ESOL aqueous solubility.

## Method

Each GCN layer performs the canonical Kipf & Welling (2017) propagation rule:

```
H' = σ( D^(-1/2) (A + I) D^(-1/2) H W )
```

i.e. every atom aggregates a normalized average of its own and its
neighbours' features, then applies a learned linear transform + nonlinearity.
Two layers are stacked, giving each atom a **2-hop receptive field**, followed
by mean-pooling over atoms (graph-level readout) and an MLP regression head.

**Baseline for comparison**: a "bag of atoms" model — atom-type counts +
molecule size, with **zero connectivity information** — fit with Random
Forest. The synthetic target is deliberately constructed so it depends on
graph topology (which atoms are bonded to which, not just how many of each
atom are present), so this comparison directly demonstrates *why* a GNN is
needed rather than just asserting it.

## Why simulated molecules?

`src/generate_molecules.py` builds small graphs (6-18 atoms, C/N/O/F) as a
random spanning tree plus a few extra edges (rings), then assigns a target
value from an explicit function that rewards **bonds directly linking two
heteroatoms** (a 1-hop topological pattern) and **electronegative-rich 2-hop
neighbourhoods** (which only a ≥2-layer GNN's receptive field can see) —
alongside standard composition terms. This keeps the project fully
offline/reproducible while giving the GNN a genuine structural signal to
exploit. Swap `load_molecules()` for real SMILES parsed with RDKit (e.g. the
MoleculeNet ESOL dataset) to run the identical model on real data.

## Results

| Model | Test MSE | Test R² |
|---|---|---|
| **GCN (uses graph structure)** | **0.138** | **0.886** |
| Bag-of-atoms + Random Forest (composition only) | 0.225 | 0.814 |

The GCN achieves ~39% lower test MSE than the composition-only baseline,
consistent with the target's built-in dependence on bonding topology.

![GCN vs baseline](results/gcn_vs_baseline.png)

## Usage

```bash
pip install -r requirements.txt
python src/generate_molecules.py   # generates data/
python src/train.py                # trains GCN + baseline, writes results/
```

## Repository structure

```
├── src/
│   ├── generate_molecules.py   # synthetic molecular graph + topology-dependent target generator
│   └── train.py                # GCN (from-scratch message passing) + Random Forest baseline
├── data/                       # generated molecular graphs (git-ignored, regenerate via script)
├── results/                    # training curves, predicted-vs-true plots, model weights
└── requirements.txt
```

## Author

Amirhossein Soltani — Bioinformatician / Computational Biologist. Background
includes Graph Neural Networks, PyTorch/TensorFlow/Scikit-learn, and
structural/molecular bioinformatics (AlphaFold3, molecular docking).
