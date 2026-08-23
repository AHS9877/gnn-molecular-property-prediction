"""
generate_molecules.py
-----------------------
Generates a synthetic dataset of small molecular graphs with a
structure-dependent target property (analogous to aqueous solubility
prediction, e.g. the ESOL benchmark used in MoleculeNet).

Each molecule is represented exactly as a GNN expects:
    - a node feature matrix (one row per atom: element one-hot,
      degree, aromaticity flag)
    - an adjacency structure (bond graph, built as a random spanning
      tree plus a few extra edges/rings so molecules aren't just
      chains)

The target property is generated from an explicit, non-trivial
function of composition AND graph topology (electronegative-atom
fraction increases solubility; carbon/aromatic content and ring count
decrease it; molecule size has a mild penalty) -- so a model that only
looks at atom counts (bag-of-atoms) will underperform a model that can
actually use the graph structure, which is exactly the point a GNN is
meant to demonstrate.

Swap `load_molecules()` in train.py for real SMILES parsed with RDKit
(e.g. the MoleculeNet ESOL dataset) to run the identical model on real
data.
"""
import numpy as np
import networkx as nx
import pickle
from pathlib import Path

RNG = np.random.default_rng(11)
OUT_DIR = Path(__file__).resolve().parent.parent / "data"

# Simplified atom vocabulary: C, N, O, F
ATOMS = ["C", "N", "O", "F"]
ATOM_ELECTRONEGATIVITY = {"C": 2.55, "N": 3.04, "O": 3.44, "F": 3.98}
N_MOLECULES = 800
MIN_ATOMS, MAX_ATOMS = 6, 18


def random_molecule_graph(n_atoms: int) -> nx.Graph:
    """Random spanning tree (guarantees connectivity, like a real molecular
    skeleton) plus a few extra edges to create rings (common in real
    molecules)."""
    G = nx.random_labeled_tree(n_atoms, seed=int(RNG.integers(0, 1_000_000)))
    n_extra_edges = RNG.integers(0, max(1, n_atoms // 5))
    nodes = list(G.nodes())
    for _ in range(n_extra_edges):
        a, b = RNG.choice(nodes, size=2, replace=False)
        G.add_edge(int(a), int(b))
    return G


def assign_atoms(G: nx.Graph, aromatic_bias: float) -> dict:
    """Assign element identities; higher aromatic_bias -> more carbon-heavy
    (mimicking aromatic/hydrocarbon-rich molecules)."""
    probs_carbon_rich = [0.75, 0.10, 0.10, 0.05]
    probs_polar_rich = [0.35, 0.25, 0.30, 0.10]
    probs = [p1 * aromatic_bias + p2 * (1 - aromatic_bias)
             for p1, p2 in zip(probs_carbon_rich, probs_polar_rich)]
    probs = np.array(probs) / sum(probs)
    labels = RNG.choice(ATOMS, size=G.number_of_nodes(), p=probs)
    return {node: labels[i] for i, node in enumerate(G.nodes())}


def compute_target(G: nx.Graph, atom_labels: dict) -> float:
    """Synthetic 'solubility-like' target that depends on GRAPH TOPOLOGY, not
    just atom composition -- so a model restricted to atom counts (bag of
    atoms) cannot fully capture it, while a 2-layer GCN (which aggregates
    2-hop neighbourhood information) can:
        - rewards electronegative atoms (composition term)
        - rewards bonds directly linking two heteroatoms (1-hop pattern,
          e.g. N-O, N-N motifs increase polarity locally)
        - rewards atoms whose 2-hop neighbourhood is electronegative-rich
          (a genuinely topological, multi-hop pattern)
        - penalizes carbon fraction, ring count, and molecule size
    """
    n = G.number_of_nodes()
    electroneg = np.mean([ATOM_ELECTRONEGATIVITY[atom_labels[nd]] for nd in G.nodes()])
    carbon_frac = np.mean([atom_labels[nd] == "C" for nd in G.nodes()])
    n_rings = G.number_of_edges() - (n - 1)  # extra edges beyond spanning tree = rings
    avg_degree = np.mean([d for _, d in G.degree()])

    # 1-hop topological term: fraction of bonds connecting two heteroatoms
    hetero_bonds = sum(1 for u, v in G.edges()
                        if atom_labels[u] != "C" and atom_labels[v] != "C")
    hetero_bond_frac = hetero_bonds / max(G.number_of_edges(), 1)

    # 2-hop topological term: for each atom, the mean electronegativity of its
    # 2-hop neighbourhood (neighbours-of-neighbours) -- requires graph
    # traversal beyond immediate composition/degree, exactly what a 2-layer
    # GCN's receptive field captures
    two_hop_electroneg = []
    for node in G.nodes():
        two_hop = set()
        for nb in G.neighbors(node):
            two_hop.update(G.neighbors(nb))
        two_hop.discard(node)
        if two_hop:
            two_hop_electroneg.append(
                np.mean([ATOM_ELECTRONEGATIVITY[atom_labels[nd]] for nd in two_hop]))
    two_hop_term = np.mean(two_hop_electroneg) if two_hop_electroneg else 2.5

    target = (0.5 * (electroneg - 2.5)
              + 2.4 * hetero_bond_frac
              + 2.2 * (two_hop_term - 2.5)
              - 0.5 * carbon_frac
              - 0.35 * n_rings
              - 0.05 * n
              + RNG.normal(0, 0.20))  # measurement-noise-like term
    return float(target)


def node_features(G: nx.Graph, atom_labels: dict) -> np.ndarray:
    feats = []
    for node in G.nodes():
        one_hot = [1.0 if atom_labels[node] == a else 0.0 for a in ATOMS]
        degree = G.degree(node)
        feats.append(one_hot + [degree / 4.0])  # normalize degree roughly
    return np.array(feats, dtype=np.float32)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dataset = []

    for i in range(N_MOLECULES):
        n_atoms = int(RNG.integers(MIN_ATOMS, MAX_ATOMS + 1))
        aromatic_bias = RNG.uniform(0.0, 1.0)
        G = random_molecule_graph(n_atoms)
        atom_labels = assign_atoms(G, aromatic_bias)
        target = compute_target(G, atom_labels)
        X = node_features(G, atom_labels)
        A = nx.to_numpy_array(G, dtype=np.float32)

        dataset.append({
            "id": f"mol_{i:04d}",
            "node_features": X,
            "adjacency": A,
            "atom_labels": [atom_labels[n] for n in G.nodes()],
            "target": target,
        })

    with open(OUT_DIR / "molecules.pkl", "wb") as f:
        pickle.dump(dataset, f)

    targets = [d["target"] for d in dataset]
    print(f"Generated {len(dataset)} molecular graphs "
          f"({MIN_ATOMS}-{MAX_ATOMS} atoms each)")
    print(f"Target range: [{min(targets):.2f}, {max(targets):.2f}], "
          f"mean={np.mean(targets):.2f}, std={np.std(targets):.2f}")
    print(f"Saved to: {OUT_DIR / 'molecules.pkl'}")


if __name__ == "__main__":
    main()
