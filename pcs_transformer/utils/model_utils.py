"""Utility functions for loading a trained PrecursorChargeStateTransformerEncoder, inspecting
its metadata embeddings.

Author: Ayla Schröder
"""

from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from ..model.pcs_transformer_encoder import PrecursorChargeStateTransformerEncoder
from .config_utils import load_n_parse_config, model_kwargs_from_config

# layers renamed w/o changing them (old name -> current name), so models trained before the renaming still load
_RENAMED_STATE_DICT_PREFIXES = {
    # renamed in "Cleanup, streamlining, critical reflection (#23)": the scalar metadata layers are plain nn.Linear
    "metadata_scalar_sinusoidal_encoding_layers.": "metadata_scalar_encoding_layers.",
}


def _rename_legacy_keys(state_dict: dict) -> dict:
    """state dict w/ the keys of renamed layers (_RENAMED_STATE_DICT_PREFIXES) mapped to their current names"""
    renamed = {}
    for key, value in state_dict.items():
        for old, new in _RENAMED_STATE_DICT_PREFIXES.items():
            if key.startswith(old):
                key = new + key[len(old) :]
        renamed[key] = value
    return renamed


def load_model(
    model_dir: Path,
    config: dict | None = None,
    checkpoint_filename: str = "trained_pcs_model_state_dict.pt",
    device: str | torch.device = "cpu",
) -> torch.nn.Module:
    """Initialize a PrecursorChargeStateTransformerEncoder from a training run directory & load its
    trained weights.

    Model hyperparameters are read from `model_dir / "config_updated.yaml"` (or from the already
    parsed `config`, if given) instead of being hardcoded, so this works for any trained run
    regardless of its architecture settings.

    Args:
        model_dir (Path): training run output directory, containing config_updated.yaml and the
            model checkpoint.
        config (dict, optional): already parsed config (via load_n_parse_config), to avoid
            re-reading & re-parsing the yaml file when the caller already has it. Defaults to None,
            in which case it's loaded from `model_dir / "config_updated.yaml"`.
        checkpoint_filename (str, optional): filename of the model checkpoint inside model_dir, either
            a plain state dict or a training checkpoint, e.g. "checkpoint_best_model.pt" (see
            training_utils.save_checkpoint). Only load files you trust, training checkpoints need
            weights_only=False (RNG states). Defaults to "trained_pcs_model_state_dict.pt".
        device (str | torch.device, optional): device to load the model onto. Defaults to "cpu".

    Returns:
        torch.nn.Module: the trained model, in eval mode, on the requested device.

    Author: Ayla Schröder
    """
    model_dir = Path(model_dir)

    if config is None:
        config = load_n_parse_config(model_dir / "config_updated.yaml")

    model = PrecursorChargeStateTransformerEncoder(**model_kwargs_from_config(config))

    checkpoint = torch.load(model_dir / checkpoint_filename, map_location=device, weights_only=False)
    # strict loading; only the keys of renamed (otherwise unchanged) layers are mapped to their current names
    model.load_state_dict(_rename_legacy_keys(checkpoint.get("model_state", checkpoint)))
    model.to(device)
    model.eval()

    return model


def get_categorical_embedding_weights(model: torch.nn.Module, feature_index: int) -> np.ndarray:
    """Get the learned embedding weights of one categorical metadata feature of a trained model,
    i.e. 1 embedding vector per category (e.g. per PID or RID).

    Args:
        model (torch.nn.Module): trained PrecursorChargeStateTransformerEncoder.
        feature_index (int): position of the metadata feature inside the model_features list used
            during training, see compute_mean_categorical_embedding().

    Returns:
        np.ndarray: embedding weights, shape (number of categories, metadata_embedding_dim).

    Author: Ayla Schröder
    """
    cat_meta_emb = model.metadata_categorical_embedding_layers
    return cat_meta_emb[feature_index].weight.detach().cpu().numpy()


def compute_mean_categorical_embedding(
    model: torch.nn.Module, feature_index: int, categories: Iterable[int] | None = None
) -> np.ndarray:
    """Compute the mean embedding (across all learned categories) for one categorical metadata
    feature of a trained model.

    Useful e.g. to obtain a "mean RID embedding" that stands in for an unknown/absent raw file
    identity during PID calibration.

    Row 0 is left out of the mean: category 0 is reserved as the unknown token, it doesn't occur in the
    training data, so its weights are just the untrained random initialization. All other rows are
    expected to be trained, i.e. the category IDs of the training data must be continuous from 1 on.

    Args:
        model (torch.nn.Module): trained PrecursorChargeStateTransformerEncoder.
        feature_index (int): position of the metadata feature inside the model_features list used
            during training (e.g. `dataset_kwargs["model_features"].index("raw_file_int_categ")`), i.e. the index
            of its embedding layer.
        categories (Iterable[int], optional): only the mean of these categories (rows), e.g. the RIDs of 1
            project for a project-specific mean RID embedding. Defaults to None: all learned categories (see
            above).

    Returns:
        np.ndarray: mean embedding vector, shape (metadata_embedding_dim,).

    Author: Ayla Schröder
    """
    # mean computed w/ torch in float32 (not numpy): reproduces the float32 values of the published results
    weights = get_categorical_embedding_weights(model, feature_index)
    if categories is not None:
        return torch.from_numpy(weights[np.asarray(list(categories), dtype=np.int64)]).mean(dim=0).numpy()
    return torch.from_numpy(weights[1:]).mean(dim=0).numpy()  # row 0: untrained unknown token
