"""Real-data MoleculeNet ESOL benchmark with a Murcko scaffold split.

Dataset
-------
Delaney ESOL aqueous solubility (log mol/L), as distributed by
DeepChem/MoleculeNet. The CSV is downloaded once and cached under
``data/esol/``; it is not redistributed with this repository.

Evaluation protocol
-------------------
Molecules are grouped by Bemis-Murcko scaffold and assigned deterministically
(largest scaffold groups first) to an approximately 80/10/10
train/validation/test split. No scaffold appears in more than one partition.
This is deliberately harder and more chemically realistic than a random split,
where near-identical analogues can leak across partitions.

Models
------
1. Edge-aware graph neural network (GINE-style message passing) implemented
   directly in PyTorch, without torch_geometric.
2. Morgan fingerprint (radius 2, 2048 bits) + random forest.
3. Morgan fingerprint + ridge regression (alpha selected on validation).
4. RDKit 2D descriptors + ridge regression (alpha selected on validation).

The GNN is trained with several fixed seeds. Validation data are used only for
early stopping / ridge alpha selection; test metrics are reported afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "data" / "esol"
DEFAULT_RESULTS_DIR = ROOT / "results" / "esol"
ESOL_URLS = [
    "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv",
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
]
TARGET_COLUMN = "measured log solubility in mols per litre"
ATOMIC_NUMBERS = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]
GLOBAL_DESCRIPTOR_NAMES = [
    "MolLogP",
    "MolWt",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "FractionCSP3",
]
BOND_TYPES = [
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
]


@dataclass
class MoleculeRecord:
    smiles: str
    canonical_smiles: str
    scaffold: str
    target: float
    atom_features: np.ndarray
    edge_index: np.ndarray  # shape (2, n_edges), directed edges
    edge_features: np.ndarray  # shape (n_edges,), bond-type indices
    fingerprint: np.ndarray
    descriptors: np.ndarray
    global_features: np.ndarray


def download_esol(data_dir: Path) -> tuple[Path, str]:
    """Download/cache the DeepChem ESOL CSV and return path + SHA-256."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "delaney-processed.csv"
    if not path.exists():
        last_error: Exception | None = None
        for url in ESOL_URLS:
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    path.write_bytes(response.read())
                break
            except Exception as exc:  # pragma: no cover - network fallback
                last_error = exc
        else:  # pragma: no cover
            raise RuntimeError(f"Could not download ESOL dataset: {last_error}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, digest


def atom_feature_vector(atom: Chem.Atom) -> list[float]:
    atomic_number = atom.GetAtomicNum()
    one_hot = [float(atomic_number == z) for z in ATOMIC_NUMBERS]
    one_hot.append(float(atomic_number not in ATOMIC_NUMBERS))
    hybridization = str(atom.GetHybridization())
    return one_hot + [
        atom.GetDegree() / 4.0,
        float(atom.GetFormalCharge()),
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        atom.GetTotalNumHs() / 4.0,
        float(hybridization == "SP"),
        float(hybridization == "SP2"),
        float(hybridization == "SP3"),
        float(hybridization == "SP3D"),
        float(hybridization == "SP3D2"),
        atom.GetMass() / 100.0,
    ]


def mol_to_record(smiles: str, target: float) -> MoleculeRecord | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    canonical = Chem.MolToSmiles(mol, canonical=True)
    scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
    scaffold = (
        Chem.MolToSmiles(scaffold_mol, canonical=True)
        if scaffold_mol.GetNumAtoms()
        else "__acyclic__"
    )

    atom_features = np.array(
        [atom_feature_vector(atom) for atom in mol.GetAtoms()], dtype=np.float32
    )
    edges: list[tuple[int, int]] = []
    edge_features: list[int] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_type = bond.GetBondType()
        bond_index = BOND_TYPES.index(bond_type) if bond_type in BOND_TYPES else 0
        edges.extend([(i, j), (j, i)])
        edge_features.extend([bond_index, bond_index])

    if edges:
        edge_index = np.array(edges, dtype=np.int64).T
    else:
        edge_index = np.empty((2, 0), dtype=np.int64)

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fingerprint = np.array(
        generator.GetFingerprintAsNumPy(mol), dtype=np.float32
    )
    descriptor_dict = Descriptors.CalcMolDescriptors(mol)
    descriptors = np.array(
        [descriptor_dict[name] for name in sorted(descriptor_dict)], dtype=float
    )
    descriptors[~np.isfinite(descriptors)] = np.nan

    return MoleculeRecord(
        smiles=smiles,
        canonical_smiles=canonical,
        scaffold=scaffold,
        target=float(target),
        atom_features=atom_features,
        edge_index=edge_index,
        edge_features=np.array(edge_features, dtype=np.int64),
        fingerprint=fingerprint,
        descriptors=descriptors,
        global_features=np.array(
            [descriptor_dict[name] for name in GLOBAL_DESCRIPTOR_NAMES], dtype=float
        ),
    )


def load_esol(csv_path: Path) -> tuple[list[MoleculeRecord], dict]:
    frame = pd.read_csv(csv_path)
    if "smiles" not in frame or TARGET_COLUMN not in frame:
        raise ValueError(
            f"Unexpected ESOL columns: {list(frame.columns)}; expected smiles and {TARGET_COLUMN!r}"
        )

    records: list[MoleculeRecord] = []
    invalid = 0
    for smiles, target in zip(frame["smiles"], frame[TARGET_COLUMN]):
        record = mol_to_record(str(smiles), float(target))
        if record is None:
            invalid += 1
        else:
            records.append(record)

    # Keep all valid benchmark rows, including canonical duplicates. Duplicate
    # structures have identical Murcko scaffolds, so scaffold splitting keeps
    # them in the same partition and cannot leak them across partitions.
    unique = records
    duplicates = len(records) - len({r.canonical_smiles for r in records})

    info = {
        "rows_in_csv": int(len(frame)),
        "invalid_smiles": int(invalid),
        "duplicate_canonical_smiles_retained": int(duplicates),
        "molecules_used": int(len(unique)),
        "unique_murcko_scaffolds": int(len({r.scaffold for r in unique})),
        "target_mean": float(np.mean([r.target for r in unique])),
        "target_sd": float(np.std([r.target for r in unique], ddof=1)),
        "target_min": float(np.min([r.target for r in unique])),
        "target_max": float(np.max([r.target for r in unique])),
    }
    return unique, info


def scaffold_split(
    records: list[MoleculeRecord],
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> tuple[list[MoleculeRecord], list[MoleculeRecord], list[MoleculeRecord]]:
    """Deterministic MoleculeNet-style scaffold split.

    Scaffold groups are processed largest-first (ties broken by scaffold
    SMILES for determinism) and assigned to train until its quota is filled,
    then validation, then test. Every scaffold stays in exactly one partition.
    """
    groups: dict[str, list[MoleculeRecord]] = defaultdict(list)
    for record in records:
        groups[record.scaffold].append(record)
    ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0].scaffold))

    n = len(records)
    train_quota = int(train_fraction * n)
    validation_quota = int(validation_fraction * n)
    train: list[MoleculeRecord] = []
    validation: list[MoleculeRecord] = []
    test: list[MoleculeRecord] = []

    for group in ordered:
        if len(train) + len(group) <= train_quota:
            train.extend(group)
        elif len(validation) + len(group) <= validation_quota:
            validation.extend(group)
        else:
            test.extend(group)

    # If a very large scaffold group leaves a partition empty in a tiny test
    # fixture, move whole scaffold groups from the largest partition.
    for partition in (validation, test):
        if not partition and len(train) > len(groups):
            scaffold = train[-1].scaffold
            moved = [r for r in train if r.scaffold == scaffold]
            train = [r for r in train if r.scaffold != scaffold]
            partition.extend(moved)
    return train, validation, test


def split_summary(
    train: list[MoleculeRecord],
    validation: list[MoleculeRecord],
    test: list[MoleculeRecord],
) -> dict:
    partitions = {"train": train, "validation": validation, "test": test}
    scaffolds = {name: {r.scaffold for r in part} for name, part in partitions.items()}
    return {
        name: {
            "molecules": len(part),
            "scaffolds": len(scaffolds[name]),
            "target_mean": float(np.mean([r.target for r in part])),
            "target_sd": float(np.std([r.target for r in part], ddof=1)) if len(part) > 1 else 0.0,
        }
        for name, part in partitions.items()
    } | {
        "scaffold_overlap": {
            "train_validation": len(scaffolds["train"] & scaffolds["validation"]),
            "train_test": len(scaffolds["train"] & scaffolds["test"]),
            "validation_test": len(scaffolds["validation"] & scaffolds["test"]),
        }
    }


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def collate(records: list[MoleculeRecord]) -> dict[str, torch.Tensor]:
    features, sources, targets, edge_types, batch = [], [], [], [], []
    offset = 0
    for graph_id, record in enumerate(records):
        n_atoms = len(record.atom_features)
        features.append(record.atom_features)
        batch.extend([graph_id] * n_atoms)
        if record.edge_index.shape[1]:
            sources.append(record.edge_index[0] + offset)
            targets.append(record.edge_index[1] + offset)
            edge_types.append(record.edge_features)
        offset += n_atoms
    return {
        "x": torch.tensor(np.vstack(features), dtype=torch.float32),
        "source": torch.tensor(
            np.concatenate(sources) if sources else np.empty(0), dtype=torch.long
        ),
        "target_node": torch.tensor(
            np.concatenate(targets) if targets else np.empty(0), dtype=torch.long
        ),
        "edge_type": torch.tensor(
            np.concatenate(edge_types) if edge_types else np.empty(0),
            dtype=torch.long,
        ),
        "batch": torch.tensor(batch, dtype=torch.long),
        "global_features": torch.tensor(
            np.vstack([r.global_features for r in records]), dtype=torch.float32
        ),
        "y": torch.tensor([r.target for r in records], dtype=torch.float32),
    }


class GINEConv(nn.Module):
    """One edge-aware message-passing layer, implemented explicitly."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.bond_embedding = nn.Embedding(len(BOND_TYPES), hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.BatchNorm1d(hidden_dim)

    def forward(self, h: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        messages = F.relu(
            h[batch["source"]] + self.bond_embedding(batch["edge_type"])
        )
        aggregated = torch.zeros_like(h)
        aggregated.index_add_(0, batch["target_node"], messages)
        updated = self.mlp((1.0 + 0.0) * h + aggregated)
        return F.relu(self.norm(updated))


class MolecularGNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.10,
        global_feature_dim: int = 0,
    ):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList([GINEConv(hidden_dim) for _ in range(3)])
        self.dropout = nn.Dropout(dropout)
        self.global_feature_dim = global_feature_dim
        self.global_projection = (
            nn.Sequential(nn.Linear(global_feature_dim, hidden_dim), nn.ReLU())
            if global_feature_dim
            else None
        )
        head_input_dim = hidden_dim * (3 if global_feature_dim else 2)
        self.head = nn.Sequential(
            nn.Linear(head_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        h = F.relu(self.input_projection(batch["x"]))
        for layer in self.layers:
            h = h + self.dropout(layer(h, batch))  # residual connection
        graph_ids = batch["batch"]
        n_graphs = int(graph_ids.max().item()) + 1
        mean_pool = torch.zeros(
            n_graphs, h.shape[1], dtype=h.dtype, device=h.device
        )
        mean_pool.index_add_(0, graph_ids, h)
        counts = torch.bincount(graph_ids, minlength=n_graphs).float().unsqueeze(1)
        mean_pool = mean_pool / counts
        max_pool = torch.stack(
            [h[graph_ids == graph_id].max(dim=0).values for graph_id in range(n_graphs)]
        )
        graph_embedding = torch.cat([mean_pool, max_pool], dim=1)
        if self.global_projection is not None:
            graph_embedding = torch.cat(
                [graph_embedding, self.global_projection(batch["global_features"])],
                dim=1,
            )
        return self.head(graph_embedding).squeeze(-1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def predict_gnn(
    model: nn.Module,
    records: list[MoleculeRecord],
    target_mean: float,
    target_sd: float,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch = collate(records[start : start + batch_size])
            predictions.extend(model(batch).numpy() * target_sd + target_mean)
    return np.array(predictions)


def train_gnn_seed(
    train: list[MoleculeRecord],
    validation: list[MoleculeRecord],
    seed: int,
    epochs: int,
    patience: int,
    use_global_features: bool = False,
) -> tuple[nn.Module, dict]:
    set_seed(seed)
    y_train = np.array([r.target for r in train])
    target_mean, target_sd = float(y_train.mean()), float(y_train.std(ddof=1))
    model = MolecularGNN(
        input_dim=train[0].atom_features.shape[1],
        global_feature_dim=len(GLOBAL_DESCRIPTOR_NAMES) if use_global_features else 0,
    )
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=10
    )
    rng = np.random.default_rng(seed)
    best_state = None
    best_val_rmse = math.inf
    best_epoch = 0
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        for start in range(0, len(order), 32):
            batch_records = [train[i] for i in order[start : start + 32]]
            batch = collate(batch_records)
            y_standardised = (batch["y"] - target_mean) / target_sd
            optimiser.zero_grad()
            loss = F.mse_loss(model(batch), y_standardised)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()

        val_pred = predict_gnn(model, validation, target_mean, target_sd)
        val_rmse = metrics(np.array([r.target for r in validation]), val_pred)["rmse"]
        history.append({"epoch": epoch, "validation_rmse": val_rmse})
        scheduler.step(val_rmse)
        if val_rmse < best_val_rmse - 1e-5:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    info = {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_validation_rmse": best_val_rmse,
        "target_mean": target_mean,
        "target_sd": target_sd,
        "history": history,
    }
    return model, info


def feature_matrix(records: list[MoleculeRecord], kind: str) -> np.ndarray:
    if kind == "fingerprint":
        return np.vstack([r.fingerprint for r in records])
    if kind == "descriptors":
        return np.vstack([r.descriptors for r in records])
    raise ValueError(kind)


def fit_ridge_with_validation(
    train: list[MoleculeRecord],
    validation: list[MoleculeRecord],
    kind: str,
) -> tuple[object, float, dict]:
    x_train, x_val = feature_matrix(train, kind), feature_matrix(validation, kind)
    y_train = np.array([r.target for r in train])
    y_val = np.array([r.target for r in validation])
    candidates = {}
    best_model, best_alpha, best_rmse = None, None, math.inf
    for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0):
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=alpha),
        )
        model.fit(x_train, y_train)
        rmse = metrics(y_val, model.predict(x_val))["rmse"]
        candidates[str(alpha)] = rmse
        if rmse < best_rmse:
            best_model, best_alpha, best_rmse = model, alpha, rmse
    return best_model, float(best_alpha), candidates


def bootstrap_rmse_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 123,
) -> list[float]:
    rng = np.random.default_rng(seed)
    errors = (y_true - y_pred) ** 2
    values = [
        math.sqrt(errors[rng.integers(0, len(errors), len(errors))].mean())
        for _ in range(n_bootstrap)
    ]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def make_figure(
    y_test: np.ndarray,
    predictions: dict[str, np.ndarray],
    best_baseline: str,
    results_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    panels = [
        ("Hybrid GNN + descriptors", predictions["hybrid_gnn_descriptors_ensemble"], "#24527a"),
        (best_baseline.replace("_", " ").title(), predictions[best_baseline], "#c0392b"),
    ]
    limits = [
        min(y_test.min(), min(p.min() for _, p, _ in panels)) - 0.3,
        max(y_test.max(), max(p.max() for _, p, _ in panels)) + 0.3,
    ]
    for ax, (label, pred, colour) in zip(axes, panels):
        result = metrics(y_test, pred)
        ax.scatter(y_test, pred, s=22, alpha=0.65, color=colour)
        ax.plot(limits, limits, "k--", linewidth=1, alpha=0.5)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_xlabel("Measured log solubility (mol/L)")
        ax.set_title(
            f"{label}\nRMSE={result['rmse']:.3f}, MAE={result['mae']:.3f}, "
            f"R²={result['r2']:.3f}"
        )
    axes[0].set_ylabel("Predicted log solubility (mol/L)")
    fig.suptitle("ESOL scaffold-split test set: predicted vs measured")
    fig.tight_layout()
    fig.savefig(results_dir / "esol_predicted_vs_measured.png", dpi=200)
    plt.close(fig)


def run_benchmark(
    data_dir: Path,
    results_dir: Path,
    seeds: list[int],
    epochs: int,
    patience: int,
) -> dict:
    started = time.time()
    csv_path, digest = download_esol(data_dir)
    records, dataset_info = load_esol(csv_path)
    train, validation, test = scaffold_split(records)
    splits = split_summary(train, validation, test)
    if any(splits["scaffold_overlap"].values()):
        raise RuntimeError(f"Scaffold leakage detected: {splits['scaffold_overlap']}")

    y_val = np.array([r.target for r in validation])
    y_test = np.array([r.target for r in test])
    predictions: dict[str, np.ndarray] = {}
    model_results: dict[str, dict] = {}

    # Strong non-graph baselines. Hyperparameters are selected on validation.
    rf = RandomForestRegressor(
        n_estimators=500,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=0,
    )
    rf.fit(feature_matrix(train, "fingerprint"), [r.target for r in train])
    predictions["morgan_random_forest"] = rf.predict(
        feature_matrix(test, "fingerprint")
    )
    model_results["morgan_random_forest"] = {
        "validation": metrics(
            y_val, rf.predict(feature_matrix(validation, "fingerprint"))
        ),
        "test": metrics(y_test, predictions["morgan_random_forest"]),
        "test_rmse_bootstrap_95ci": bootstrap_rmse_ci(
            y_test, predictions["morgan_random_forest"]
        ),
    }

    ridge_details = {}
    for name, kind in (
        ("morgan_ridge", "fingerprint"),
        ("rdkit_descriptors_ridge", "descriptors"),
    ):
        model, alpha, candidates = fit_ridge_with_validation(train, validation, kind)
        predictions[name] = model.predict(feature_matrix(test, kind))
        ridge_details[name] = {
            "selected_alpha": alpha,
            "validation_rmse_by_alpha": candidates,
        }
        model_results[name] = {
            "validation": metrics(
                y_val, model.predict(feature_matrix(validation, kind))
            ),
            "test": metrics(y_test, predictions[name]),
            "test_rmse_bootstrap_95ci": bootstrap_rmse_ci(y_test, predictions[name]),
        }

    # Standardise hybrid-model global descriptors using training data only.
    global_train = np.vstack([r.global_features for r in train])
    global_mean = np.nanmean(global_train, axis=0)
    global_sd = np.nanstd(global_train, axis=0, ddof=1)
    global_sd[global_sd == 0] = 1.0
    for record in train + validation + test:
        values = np.where(np.isfinite(record.global_features), record.global_features, global_mean)
        record.global_features = (values - global_mean) / global_sd

    # Pure GNN and hybrid GNN + physicochemical descriptors, repeated seeds.
    histories = {}
    for model_name, use_global in (
        ("gnn_ensemble", False),
        ("hybrid_gnn_descriptors_ensemble", True),
    ):
        seed_results = []
        validation_predictions = []
        test_predictions = []
        histories[model_name] = {}
        for seed in seeds:
            model, info = train_gnn_seed(
                train,
                validation,
                seed,
                epochs,
                patience,
                use_global_features=use_global,
            )
            val_pred = predict_gnn(
                model, validation, info["target_mean"], info["target_sd"]
            )
            test_pred = predict_gnn(model, test, info["target_mean"], info["target_sd"])
            validation_predictions.append(val_pred)
            test_predictions.append(test_pred)
            histories[model_name][str(seed)] = info.pop("history")
            seed_results.append(
                info
                | {
                    "validation": metrics(y_val, val_pred),
                    "test": metrics(y_test, test_pred),
                }
            )
            print(
                f"{model_name} seed {seed}: best epoch {info['best_epoch']}, "
                f"val RMSE {seed_results[-1]['validation']['rmse']:.3f}, "
                f"test RMSE {seed_results[-1]['test']['rmse']:.3f}"
            )

        predictions[model_name] = np.mean(test_predictions, axis=0)
        ensemble_validation = np.mean(validation_predictions, axis=0)
        model_results[model_name] = {
            "validation": metrics(y_val, ensemble_validation),
            "test": metrics(y_test, predictions[model_name]),
            "test_rmse_bootstrap_95ci": bootstrap_rmse_ci(
                y_test, predictions[model_name]
            ),
            "individual_seeds": {
                "seeds": seed_results,
                "test_rmse_mean": float(np.mean([r["test"]["rmse"] for r in seed_results])),
                "test_rmse_sd": float(np.std([r["test"]["rmse"] for r in seed_results], ddof=1))
                if len(seed_results) > 1
                else 0.0,
                "test_mae_mean": float(np.mean([r["test"]["mae"] for r in seed_results])),
                "test_r2_mean": float(np.mean([r["test"]["r2"] for r in seed_results])),
            },
        }

    baseline_names = [
        "morgan_random_forest",
        "morgan_ridge",
        "rdkit_descriptors_ridge",
    ]
    best_baseline = min(
        baseline_names, key=lambda name: model_results[name]["validation"]["rmse"]
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    prediction_frame = pd.DataFrame(
        {
            "smiles": [r.smiles for r in test],
            "canonical_smiles": [r.canonical_smiles for r in test],
            "murcko_scaffold": [r.scaffold for r in test],
            "measured_log_solubility": y_test,
            "gnn_ensemble_prediction": predictions["gnn_ensemble"],
            "hybrid_gnn_descriptors_ensemble_prediction": predictions[
                "hybrid_gnn_descriptors_ensemble"
            ],
            "morgan_random_forest_prediction": predictions["morgan_random_forest"],
            "morgan_ridge_prediction": predictions["morgan_ridge"],
            "rdkit_descriptors_ridge_prediction": predictions[
                "rdkit_descriptors_ridge"
            ],
        }
    )
    prediction_frame.to_csv(results_dir / "test_predictions.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": name,
                "validation_rmse": model_results[name]["validation"]["rmse"],
                "validation_mae": model_results[name]["validation"]["mae"],
                "validation_r2": model_results[name]["validation"]["r2"],
                "test_rmse": model_results[name]["test"]["rmse"],
                "test_mae": model_results[name]["test"]["mae"],
                "test_r2": model_results[name]["test"]["r2"],
                "test_rmse_ci_low": model_results[name][
                    "test_rmse_bootstrap_95ci"
                ][0],
                "test_rmse_ci_high": model_results[name][
                    "test_rmse_bootstrap_95ci"
                ][1],
            }
            for name in baseline_names + ["gnn_ensemble", "hybrid_gnn_descriptors_ensemble"]
        ]
    ).to_csv(results_dir / "model_metrics.csv", index=False)
    make_figure(y_test, predictions, best_baseline, results_dir)

    summary = {
        "dataset": dataset_info
        | {
            "name": "MoleculeNet ESOL / Delaney aqueous solubility",
            "target": "measured log solubility in mols per litre",
            "source_urls": ESOL_URLS,
            "cached_file": str(csv_path.relative_to(ROOT)),
            "sha256": digest,
        },
        "split": splits
        | {
            "method": "deterministic Bemis-Murcko scaffold split, largest scaffold groups first",
            "target_fractions": {"train": 0.8, "validation": 0.1, "test": 0.1},
        },
        "models": model_results,
        "ridge_selection": ridge_details,
        "best_baseline_by_validation_rmse": best_baseline,
        "gnn_training_histories": histories,
        "configuration": {
            "seeds": seeds,
            "maximum_epochs": epochs,
            "early_stopping_patience": patience,
            "gnn": "3-layer edge-aware GINE-style message passing, hidden_dim=64, mean+max pooling",
            "hybrid_global_descriptors": GLOBAL_DESCRIPTOR_NAMES,
            "atom_feature_dimension": int(train[0].atom_features.shape[1]),
            "morgan_fingerprint": "radius=2, 2048 bits",
            "descriptor_count": int(train[0].descriptors.shape[0]),
        },
        "runtime_seconds": time.time() - started,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "rdkit": Chem.rdBase.rdkitVersion,
        },
        "limitations": [
            "ESOL is small (about 1.1k molecules), so scaffold-split test metrics have substantial sampling uncertainty.",
            "A single deterministic scaffold split is used; repeated scaffold splits would give a stronger estimate of split sensitivity.",
            "The GNN is intentionally compact and trained from scratch without pretraining or extensive hyperparameter search.",
            "Morgan fingerprints already encode local substructure, so they are a strong baseline rather than a composition-only straw man.",
            "Predictions are for the Delaney experimental assay context and should not be treated as universal solubility estimates.",
        ],
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke run: one seed and at most five epochs.",
    )
    args = parser.parse_args()
    seeds = [0] if args.quick else args.seeds
    epochs = min(args.epochs, 5) if args.quick else args.epochs
    summary = run_benchmark(
        args.data_dir, args.results_dir, seeds, epochs, args.patience
    )
    print(json.dumps(summary["models"], indent=2))
    print(f"\nResults written to {args.results_dir}")


if __name__ == "__main__":
    main()
