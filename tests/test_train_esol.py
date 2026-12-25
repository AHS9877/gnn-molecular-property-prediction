import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from train_esol import (  # noqa: E402
    MolecularGNN,
    collate,
    metrics,
    mol_to_record,
    scaffold_split,
    split_summary,
)


class TestESOLBenchmark(unittest.TestCase):
    def test_molecule_featurisation(self):
        record = mol_to_record("CC(=O)Oc1ccccc1C(=O)O", -1.0)  # aspirin
        self.assertIsNotNone(record)
        self.assertEqual(record.atom_features.shape[0], 13)
        self.assertEqual(record.edge_index.shape[0], 2)
        self.assertEqual(record.fingerprint.shape, (2048,))
        self.assertTrue(record.scaffold)

    def test_invalid_smiles_rejected(self):
        self.assertIsNone(mol_to_record("not-a-smiles", 0.0))

    def test_scaffold_split_has_no_overlap(self):
        smiles = [
            "c1ccccc1",
            "Cc1ccccc1",
            "Oc1ccccc1",
            "c1ccncc1",
            "Cc1ccncc1",
            "c1ccc2[nH]ccc2c1",
            "CCO",
            "CCCO",
            "CCCCO",
            "CC(=O)O",
        ]
        records = [mol_to_record(s, float(i)) for i, s in enumerate(smiles)]
        records = [r for r in records if r is not None]
        train, validation, test = scaffold_split(records)
        summary = split_summary(train, validation, test)
        self.assertEqual(summary["scaffold_overlap"]["train_validation"], 0)
        self.assertEqual(summary["scaffold_overlap"]["train_test"], 0)
        self.assertEqual(summary["scaffold_overlap"]["validation_test"], 0)
        self.assertEqual(len(train) + len(validation) + len(test), len(records))

    def test_gnn_forward_and_metrics(self):
        records = [
            mol_to_record("CCO", -0.3),
            mol_to_record("c1ccccc1", -1.6),
        ]
        batch = collate(records)
        model = MolecularGNN(input_dim=records[0].atom_features.shape[1], hidden_dim=16)
        model.eval()
        with torch.no_grad():
            output = model(batch)
        self.assertEqual(tuple(output.shape), (2,))
        result = metrics(np.array([1.0, 2.0]), np.array([1.0, 3.0]))
        self.assertAlmostEqual(result["rmse"], np.sqrt(0.5))
        self.assertAlmostEqual(result["mae"], 0.5)


if __name__ == "__main__":
    unittest.main()
