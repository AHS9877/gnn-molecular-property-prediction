# Graph Neural Network for Molecular Property Prediction

![CI](https://github.com/AHS9877/gnn-molecular-property-prediction/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![License](https://img.shields.io/badge/license-MIT-green)

Edge-aware graph neural network implemented directly in PyTorch (no
`torch_geometric`) and benchmarked on the **real MoleculeNet ESOL aqueous
solubility dataset** using a Bemis–Murcko **scaffold split**, against strong
Morgan-fingerprint and RDKit-descriptor baselines.

## Real-data benchmark: ESOL solubility

ESOL contains **1,128 compounds** with measured aqueous solubility
(log mol/L). All SMILES parsed successfully with RDKit; the dataset contains
**269 unique Murcko scaffolds**.

Molecules were assigned deterministically by scaffold group, largest groups
first, to an approximately 80/10/10 split:

| Partition | Molecules | Scaffolds | Mean log solubility |
|---|---:|---:|---:|
| Train | 902 | 59 | −2.864 |
| Validation | 112 | 96 | −3.703 |
| Test | 114 | 114 | −3.881 |

**Scaffold overlap between every pair of partitions is zero.** This is much
more demanding than a random split: test molecules contain core structures not
seen during training, and the test target distribution is shifted toward less
soluble compounds.

### Models

- **Pure GNN:** three edge-aware GINE-style message-passing layers
  (hidden dimension 64), atom features for element, degree, charge,
  aromaticity, ring membership, hydrogens and hybridisation; bond-type
  embeddings; mean + max graph pooling.
- **Hybrid GNN + descriptors:** the same graph encoder combined with eight
  physicochemical descriptors (MolLogP, molecular weight, TPSA, H-bond
  donors/acceptors, rotatable bonds, ring count and fraction sp³),
  standardised using training data only.
- **Morgan fingerprint + random forest:** radius-2, 2048-bit fingerprints.
- **Morgan fingerprint + ridge:** regularisation selected on validation.
- **RDKit descriptors + ridge:** 217 descriptors, median imputation,
  standardisation and validation-selected regularisation.

Both GNN variants were trained with seeds 0, 1 and 2, early stopping on
validation RMSE. Reported GNN metrics below are for the three-seed ensemble;
individual-seed results and bootstrap confidence intervals are in
[`results/esol/summary.json`](results/esol/summary.json).

### Results

| Model | Validation RMSE | Test RMSE | Test MAE | Test R² | Test RMSE 95% bootstrap CI |
|---|---:|---:|---:|---:|---:|
| Morgan fingerprint + random forest | 1.652 | 1.814 | 1.360 | 0.298 | 1.527–2.093 |
| Morgan fingerprint + ridge | 1.818 | 2.007 | 1.535 | 0.140 | 1.732–2.286 |
| RDKit descriptors + ridge | 0.811 | **0.874** | **0.661** | **0.837** | 0.727–1.028 |
| Pure GNN ensemble | 0.831 | 1.158 | 0.903 | 0.714 | 0.981–1.339 |
| **Hybrid GNN + descriptors ensemble** | **0.590** | 0.881 | 0.686 | 0.834 | 0.743–1.018 |

Individual-seed test RMSE was **1.191 ± 0.052** for the pure GNN and
**0.904 ± 0.035** for the hybrid model.

![ESOL predicted vs measured solubility](results/esol/esol_predicted_vs_measured.png)

### Honest interpretation

The pure GNN substantially outperforms both Morgan-fingerprint baselines on
unseen scaffolds, but it does **not** beat a well-regularised RDKit-descriptor
ridge model. That is scientifically plausible: solubility is strongly driven
by global physicochemical properties such as lipophilicity, polarity and
molecular size, which descriptors encode directly.

Adding only eight physicochemical descriptors to the graph encoder improves
test RMSE from 1.158 to 0.881 and gives the best validation performance by a
wide margin. On the held-out scaffold test set, the hybrid model is
effectively tied with descriptor ridge (0.881 vs 0.874 RMSE, with overlapping
bootstrap intervals). The result therefore supports a hybrid
graph + physicochemical representation, not a claim that a small GNN trained
from scratch is universally superior.

Machine-readable outputs:

- [`results/esol/model_metrics.csv`](results/esol/model_metrics.csv)
- [`results/esol/test_predictions.csv`](results/esol/test_predictions.csv)
- [`results/esol/summary.json`](results/esol/summary.json)

The full benchmark took about **5.6 minutes** on CPU in the recorded run.

## Synthetic sanity check

The original synthetic workflow remains available to verify message passing on
graphs whose target is explicitly topology-dependent:

```bash
python src/generate_molecules.py
python src/train.py
```

In that controlled setting, the GCN obtained test MSE 0.138 / R² 0.886 versus
0.225 / 0.814 for a composition-only bag-of-atoms random forest. Those numbers
validate implementation behaviour only and are not biological evidence; the
ESOL scaffold-split benchmark above is the real-data result.

## Usage

```bash
pip install -r requirements.txt

# Full real-data ESOL benchmark: downloads/caches ESOL, trains baselines,
# pure GNN and hybrid GNN with three seeds, writes results/esol/
python src/train_esol.py

# Fast smoke run
python src/train_esol.py --quick --results-dir /tmp/esol-smoke-results

# Unit tests
python -m unittest discover -s tests -v
```

The ESOL CSV is downloaded from DeepChem/MoleculeNet and cached under
`data/esol/`; it is not redistributed with this repository. Its SHA-256 and
source URLs are recorded in `results/esol/summary.json`.

## Limitations

- ESOL is small, and a single deterministic scaffold split gives a noisy
  estimate of generalisation. Repeated scaffold splits would be stronger.
- The GNN is compact, trained from scratch, and not extensively
  hyperparameter-tuned or pretrained.
- Morgan fingerprints already encode local substructures, so they are not a
  composition-only straw-man baseline.
- Descriptor models can exploit global physicochemical signals that a pure
  graph encoder must learn indirectly from only 902 training molecules.
- Predictions apply to the Delaney assay context and should not be treated as
  universal solubility estimates.

## Repository structure

```text
├── src/
│   ├── train_esol.py          # Real ESOL scaffold-split benchmark
│   ├── generate_molecules.py  # Synthetic graph generator
│   └── train.py               # Synthetic GCN sanity check
├── tests/
│   └── test_train_esol.py
├── results/
│   └── esol/                  # Metrics, predictions, figure and summary
├── CITATION.cff
└── requirements.txt
```

## Author

**Amirhossein Soltani** — computational biologist / bioinformatician.  
MSc Bioinformatics, University of Leicester. Research interests include
molecular machine learning, structural bioinformatics, genomics and
reproducible computational workflows.
