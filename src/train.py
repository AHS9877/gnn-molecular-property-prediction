"""
train.py
--------
A Graph Convolutional Network (GCN), implemented from scratch in
PyTorch (no torch_geometric dependency, so the message-passing math is
fully explicit), trained to predict a molecular property from graph
structure -- the same task formulation as MoleculeNet benchmarks
(e.g. ESOL aqueous solubility).

Each GCN layer performs: H' = sigma( D^-1/2 (A+I) D^-1/2 H W )
i.e. every atom aggregates a normalized average of its neighbours'
(and its own) features, then applies a learned linear transform + a
nonlinearity -- the canonical Kipf & Welling (2017) formulation.

Graph-level readout is mean-pooling over atoms, followed by an MLP
regression head.

Baseline for comparison: a "bag of atoms" model (atom-type counts +
molecule size, no graph structure at all) fit with Random Forest --
because the whole point of a GNN is to show that structure helps
beyond composition alone.

Run with: python src/train.py
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import pickle
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

torch.manual_seed(0)
np.random.seed(0)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
ATOMS = ["C", "N", "O", "F"]


def normalized_adjacency(A: np.ndarray) -> np.ndarray:
    """D^-1/2 (A+I) D^-1/2, the standard GCN propagation matrix."""
    A_hat = A + np.eye(A.shape[0], dtype=np.float32)
    deg = A_hat.sum(axis=1)
    d_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    d_inv_sqrt[deg == 0] = 0
    D_inv_sqrt = np.diag(d_inv_sqrt)
    return (D_inv_sqrt @ A_hat @ D_inv_sqrt).astype(np.float32)


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, H, A_norm):
        # A_norm: (n_nodes, n_nodes), H: (n_nodes, in_dim)
        return self.linear(A_norm @ H)


class MolecularGCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.gcn1 = GCNLayer(in_dim, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(hidden_dim, 1),
        )

    def forward(self, H, A_norm):
        H = self.relu(self.gcn1(H, A_norm))
        H = self.relu(self.gcn2(H, A_norm))
        graph_embedding = H.mean(dim=0)  # mean-pool over atoms -> graph-level readout
        return self.head(graph_embedding).squeeze(-1)


def train_gcn(train_set, val_set, epochs: int = 60, lr: float = 5e-3):
    in_dim = train_set[0]["node_features"].shape[1]
    model = MolecularGCN(in_dim=in_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for mol in train_set:
            H = torch.from_numpy(mol["node_features"])
            A_norm = torch.from_numpy(normalized_adjacency(mol["adjacency"]))
            y = torch.tensor(mol["target"], dtype=torch.float32)

            optimizer.zero_grad()
            pred = model(H, A_norm)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for mol in val_set:
                H = torch.from_numpy(mol["node_features"])
                A_norm = torch.from_numpy(normalized_adjacency(mol["adjacency"]))
                y = torch.tensor(mol["target"], dtype=torch.float32)
                pred = model(H, A_norm)
                val_losses.append(criterion(pred, y).item())

        history["train_loss"].append(np.mean(train_losses))
        history["val_loss"].append(np.mean(val_losses))
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  epoch {epoch+1:3d}/{epochs} | train_MSE={np.mean(train_losses):.4f} "
                  f"| val_MSE={np.mean(val_losses):.4f}")

    return model, history


def predict_gcn(model, dataset):
    model.eval()
    preds = []
    with torch.no_grad():
        for mol in dataset:
            H = torch.from_numpy(mol["node_features"])
            A_norm = torch.from_numpy(normalized_adjacency(mol["adjacency"]))
            preds.append(model(H, A_norm).item())
    return np.array(preds)


def bag_of_atoms_features(dataset):
    """Pure composition features: atom-type counts + molecule size only.
    Deliberately discards ALL connectivity/topology information, to serve
    as the baseline a GNN should beat if graph structure (bond
    arrangement, 2-hop neighbourhoods) is actually informative -- which,
    by construction of the synthetic target, it is."""
    feats = []
    for mol in dataset:
        counts = [mol["atom_labels"].count(a) for a in ATOMS]
        n_atoms = len(mol["atom_labels"])
        feats.append(counts + [n_atoms])
    return np.array(feats)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(DATA_DIR / "molecules.pkl", "rb") as f:
        dataset = pickle.load(f)

    train_val, test_set = train_test_split(dataset, test_size=0.2, random_state=0)
    train_set, val_set = train_test_split(train_val, test_size=0.15, random_state=0)
    print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")

    print("\n" + "=" * 60)
    print("Training Graph Convolutional Network")
    model, history = train_gcn(train_set, val_set, epochs=60)

    gcn_preds = predict_gcn(model, test_set)
    true_vals = np.array([m["target"] for m in test_set])
    gcn_mse = mean_squared_error(true_vals, gcn_preds)
    gcn_r2 = r2_score(true_vals, gcn_preds)
    print(f"\nGCN test set -> MSE: {gcn_mse:.4f}, R2: {gcn_r2:.4f}")

    print("\nTraining bag-of-atoms + Random Forest baseline (no graph structure)")
    X_train = bag_of_atoms_features(train_val)
    y_train = np.array([m["target"] for m in train_val])
    X_test = bag_of_atoms_features(test_set)

    rf = RandomForestRegressor(n_estimators=300, max_depth=6, random_state=0)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_mse = mean_squared_error(true_vals, rf_preds)
    rf_r2 = r2_score(true_vals, rf_preds)
    print(f"Baseline (bag-of-atoms + RF) test set -> MSE: {rf_mse:.4f}, R2: {rf_r2:.4f}")

    # --- Plots ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("GCN training curves"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("MSE loss")
    axes[0].legend()

    lims = [min(true_vals.min(), gcn_preds.min()) - 0.3, max(true_vals.max(), gcn_preds.max()) + 0.3]
    axes[1].scatter(true_vals, gcn_preds, alpha=0.6, s=18, label=f"GCN (R2={gcn_r2:.3f})")
    axes[1].plot(lims, lims, "k--", alpha=0.4)
    axes[1].set_xlabel("True target"); axes[1].set_ylabel("Predicted"); axes[1].set_title("GCN: predicted vs true")
    axes[1].legend()

    axes[2].scatter(true_vals, rf_preds, alpha=0.6, s=18, color="tab:orange",
                    label=f"Bag-of-atoms+RF (R2={rf_r2:.3f})")
    axes[2].plot(lims, lims, "k--", alpha=0.4)
    axes[2].set_xlabel("True target"); axes[2].set_ylabel("Predicted"); axes[2].set_title("Baseline: predicted vs true")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "gcn_vs_baseline.png", dpi=150)
    plt.close()

    with open(RESULTS_DIR / "results_summary.txt", "w") as f:
        f.write(f"GCN (graph structure)         -> Test MSE: {gcn_mse:.4f}, R2: {gcn_r2:.4f}\n")
        f.write(f"Bag-of-atoms + RandomForest    -> Test MSE: {rf_mse:.4f}, R2: {rf_r2:.4f}\n")
        f.write(f"\nGCN improvement over baseline: "
                f"{(1 - gcn_mse / rf_mse) * 100:.1f}% lower MSE\n")

    torch.save(model.state_dict(), RESULTS_DIR / "gcn_weights.pt")
    print(f"\nSaved figure, summary, and model weights to {RESULTS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
