"""Backward compatibility: the trained (dominant CS) models of the publication still load & run. Only on the cluster
(skipped if the model folder isn't available)."""

import copy
from pathlib import Path

import pytest
import torch

from pcs_transformer.utils import default_criterion, load_model, load_n_parse_config

MODEL_ROOT = Path("/cmnfs/proj/CSD_pred/ayla_transformer/rerun_models_for_publ")
WEIGHTS = "trained_pcs_model_state_dict.pt"
MODEL_DIRS = sorted(p for p in MODEL_ROOT.glob("*") if (p / WEIGHTS).exists()) if MODEL_ROOT.exists() else []

pytestmark = pytest.mark.skipif(not MODEL_DIRS, reason=f"no trained models in {MODEL_ROOT}")


@pytest.mark.parametrize("model_dir", MODEL_DIRS, ids=[d.name for d in MODEL_DIRS])
def test_trained_model_loads_and_runs(model_dir):
    config = load_n_parse_config(model_dir / "config_updated.yaml")
    model = load_model(model_dir, config=copy.deepcopy(config))
    default_criterion(config)

    alphabet = config["shared_of_data_n_model"]["alphabet"]
    src = torch.full((4, 42), alphabet.get("-", 0))
    src[:, :10] = max(alphabet.values())
    categorical = [torch.zeros(4, dtype=torch.long) for _ in (config["model"]["categorical_meta_feat_nr_cat"] or [])]
    scalar = [torch.rand(4) for _ in range(config["model"]["scalar_meta_features_count"])]
    logits = model(src, scalar or None, categorical or None)
    if config["model"]["model_flavour"] == "dominant":
        assert torch.allclose(model.to_probabilities(logits), torch.softmax(logits, -1))
