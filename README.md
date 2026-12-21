# PCS Transformer

**Precursor charge state (PCS) prediction** with a Transformer encoder architecture in PyTorch, designed to
generalize across experimental heterogeneity.

## Table of contents

- [Overview](#overview)
- [Installation](#installation)
- [Usage](#usage)
- [Tests](#tests)
- [Repository structure](#repository-structure)
- [Related repositories](#related-repositories)
- [Author & lab](#author--lab)
- [Acknowledgements](#acknowledgements)
- [License](#license)
- [How to cite](#how-to-cite)

## Overview

In LC-MS/MS-based proteomics, a peptide is observed in one or several charge states. Their relative
abundances (charge state distribution, CSD) depend on the peptide sequence & modifications, but also strongly on
the experimental setup. From the (modified) peptide sequence, the PCS Transformer predicts:

| Model flavour | Prediction | Default loss | Label column (example configs) |
| --- | --- | --- | --- |
| `relative` | full charge state distribution (CSD) over charges 1–6 | cosine loss (entmax15 output normalization), multi-CS labels gradually up-weighted ×2 | `csd_vector` |
| `dominant` | dominant (most abundant) charge state | cross entropy | `dominant_cs_vector` |
| `observed` | set of observed charge states (experimental) | binary cross entropy | |

Key features:

- **Metadata integration**: categorical (e.g. project ID (PID), raw file ID (RID), instrument) & scalar metadata
  are embedded & integrated with the sequence before the Transformer layers (`pre_transf_concat` / `pre_transf_mult`).
- **PID / RID calibration for unseen data**: for datasets the model has not seen during training, the best-fitting
  known project / raw file embedding is selected on a small set of calibration peptides before inference
  (`utils/calibration_utils.py`, `utils/inference_utils.run_inference()`); selection by default: CSD models the lowest
  RPS macro (the early stopping score), dominant CS models the lowest mean loss.
- Training with [DLOmix](https://github.com/wilhelm-lab/dlomix) `ChargeStateDataset`s (PyTorch backend), early
  stopping, LR warm-up & scheduling, custom distribution losses (`utils/custom_losses.py`) & tracking with
  [Weights & Biases](https://wandb.ai).

The training data (MS1-level CSDs) were created with
[biosaur2_CSD_extraction](https://github.com/wilhelm-lab/biosaur2_CSD_extraction).

## Installation

Requires Python ≥ 3.10 (developed with Python 3.12) & a CUDA-capable GPU for training.

```bash
git clone https://github.com/wilhelm-lab/pcs_transformer.git
cd pcs_transformer

conda create -n pcs_transformer python=3.12
conda activate pcs_transformer

# optional: PyTorch build matching your CUDA version, see https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu126

pip install -e .            # add ".[dev]" for pytest, ruff & pre-commit
```

To reproduce the exact environment used for the publication (Python 3.12, CUDA 12.6), install the pinned versions
first: `pip install -r requirements.txt`.

The model graph plot (`torchview`) additionally needs the [graphviz](https://graphviz.org/download/) system package.

The DLOmix backend must be set to PyTorch **before** `dlomix` is imported:

```python
import os

os.environ["DLOMIX_BACKEND"] = "pytorch"
```

## Usage

### Training

Training is driven by a YAML config & started with

```bash
python pcs_transformer/train_pcs_transformer.py -c config.yaml
```

The config contains the sections `general` (output dir, model name, cache dir for the processed dataset), `wandb`,
`data` (train / val / test parquet files, batch size, encoding scheme), `model` (architecture, model flavour,
metadata integration), `shared_of_data_n_model`, `shared_of_data_n_training` (sequence, label & metadata feature
columns), `optimizer`, `loss` & `training` (epochs, seed, early stopping, warm-up, LR scheduler). Complete, commented
examples are the SLURM scripts, which write the config & start the training:

- `pcs_transformer/run_train_pcs_transformer_CSD.sh`: CSD model (`relative` flavour)
- `pcs_transformer/run_train_pcs_transformer_domCS.sh`: dominant charge state model (`dominant` flavour)

The model always returns logits. For CSD models, `model > output_normalization` (`entmax15` (default) or `softmax`)
is the one normalization logits -> probabilities used by the loss, the validation metrics, inference & calibration
(`model/output_normalization.py`). Dominant CS models: the MCC on the validation set, CSD models: the loss-independent score
`val_rps_macro` = 1/2 · (RPS on single-CS + RPS on multi-CS peptides) controls early stopping & ReduceLROnPlateau.
CSD models can up-weight peptides w/ a multi-CS label in the loss: `loss > multi_cs_weight` (weighted mean, 1 = none),
for all multi-CS labels alike or, w/ `loss > multimodal_weighting: True`, gradually: `multi_cs_weight * (number of CSs -
1)`. Default CSD loss setting (chosen in a loss screen; used if `loss > loss_method` is not given, see
`utils/config_utils.resolve_default_csd_loss()`): `cosine_loss` w/ `entmax15`, `multi_cs_weight: 2` &
`multimodal_weighting: True`. Configs that set a `loss_method` keep `multi_cs_weight` 1 (no weighting) if it is not given. Combined losses: `loss_method: "weighted_sum_loss"` w/ a list of terms (loss, weight, typical size), see
`utils/loss_utils.weighted_sum_loss_criterion()`.

Each run writes to its output dir: the parsed config incl. runtime parameters (`config_updated.yaml`, e.g. the learned
alphabet), checkpoints, the best model state & its metrics, and the known PID / RID mappings needed for calibration.
Log in to W&B (`wandb login`) or run offline (`WANDB_MODE=offline`).

### Inference on unseen data

```python
from pcs_transformer.utils import evaluate_predictions_per_group, load_model, load_n_parse_config, run_inference

config = load_n_parse_config(MODEL_DIR / "config_updated.yaml")
model = load_model(MODEL_DIR, config=config)

predictions = run_inference(
    model=model,
    config=config,
    outdir=OUTDIR,
    orig_df=holdout_df,  # per-sequence table of one or more unseen datasets
    group_cols=("PXD_id", "raw_file_int_categ"),  # calibration & inference per group
    devices=["cuda:0"],
)
eval_per_seq, eval_per_group = evaluate_predictions_per_group(
    per_seq_df=predictions, outdir=OUTDIR, num_charges=6, group_cols=("PXD_id", "raw_file_int_categ")
)
```

A full example is given in `pcs_transformer/inference_unseen_data.ipynb`.

## Tests

```bash
pytest tests
```

Losses, output normalization & config resolution, evaluation metrics, validation. `tests/test_trained_models.py` checks
that the trained models of the publication load & run; it is skipped where their folder isn't available (outside
the cluster).

## Repository structure

```
pcs_transformer/
├── train_pcs_transformer.py         # training & validation (entry point)
├── run_train_pcs_transformer_*.sh   # SLURM scripts incl. example configs
├── inference_unseen_data.ipynb      # inference w/ PID / RID calibration
├── model/                           # PrecursorChargeStateTransformerEncoder & its output normalization (logits -> probabilities)
├── layers/                          # positional encoding
├── resources/                       # known PID / RID mappings of the training data (combi40)
└── utils/                           # config, training, losses, evaluation, calibration, inference & model loading
tests/                               # pytest tests
```

## Related repositories

- [biosaur2_CSD_extraction](https://github.com/wilhelm-lab/biosaur2_CSD_extraction): extraction of MS1-level
  charge state distributions from raw files (training data)
- [pcs_toolkit](https://github.com/wilhelm-lab/pcs_toolkit): data processing (metadata encoding, data splitting),
  plotting & SOTA model inference for benchmarking
- [DLOmix](https://github.com/wilhelm-lab/dlomix): deep learning framework for proteomics, provides the dataset classes

## Author & lab

**Ayla Schröder** ([ayla.schroeder@tum.de](mailto:ayla.schroeder@tum.de))

[Computational Mass Spectrometry](https://www.mls.ls.tum.de/compms/) (Wilhelm lab), TUM School of Life Sciences,
Technical University of Munich, Freising, Germany · [github.com/wilhelm-lab](https://github.com/wilhelm-lab)

Questions & bug reports: please open an [issue](https://github.com/wilhelm-lab/pcs_transformer/issues).

## Acknowledgements

Many thanks to the contributors:

- **Annette Seitz**
- **Noah Nußbaumer**
- **Nicholas Lee**
- **Adrian Hoelzlwimmer**

## License

This project is licensed under the MIT License, see [LICENSE](LICENSE).

## How to cite

> *Placeholder: citation of the upcoming publication will be added here.*

```bibtex
@article{TODO,
  title   = {TODO},
  author  = {Schr{\"o}der, Ayla and TODO},
  journal = {TODO},
  year    = {TODO},
  doi     = {TODO}
}
```
