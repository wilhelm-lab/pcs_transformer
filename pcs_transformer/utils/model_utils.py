"""Utility functions for loading a trained PrecursorChargeStateTransformerEncoder, inspecting
its metadata embeddings.

Author: Ayla Schröder
"""

from pathlib import Path

import numpy as np
import torch

from ..model.pcs_transformer_encoder import PrecursorChargeStateTransformerEncoder
from .config_utils import load_n_parse_config, model_kwargs_from_config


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
        checkpoint_filename (str, optional): filename of the model checkpoint inside model_dir.
            Defaults to "trained_pcs_model_state_dict.pt".
        device (str | torch.device, optional): device to load the model onto. Defaults to "cpu".

    Returns:
        torch.nn.Module: the trained model, in eval mode, on the requested device.

    Author: Ayla Schröder
    """
    model_dir = Path(model_dir)

    if config is None:
        config = load_n_parse_config(model_dir / "config_updated.yaml")

    model = PrecursorChargeStateTransformerEncoder(**model_kwargs_from_config(config))

    state_dict = torch.load(model_dir / checkpoint_filename, map_location=device)
    model.load_state_dict(state_dict)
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


def compute_mean_categorical_embedding(model: torch.nn.Module, feature_index: int) -> np.ndarray:
    """Compute the mean embedding (across all learned categories) for one categorical metadata
    feature of a trained model.

    Useful e.g. to obtain a "mean RID embedding" that stands in for an unknown/absent raw file
    identity during PID calibration.

    Args:
        model (torch.nn.Module): trained PrecursorChargeStateTransformerEncoder.
        feature_index (int): position of the metadata feature inside the model_features list used
            during training (e.g. `dataset_kwargs["model_features"].index("raw_file_int_categ")`).
            This must match the index convention used by
            pcs_transformer.utils.inference_utils.model_inference (index 0 = PID-alone or
            PID-then-RID, index 1 = RID-after-PID).

    Returns:
        np.ndarray: mean embedding vector, shape (metadata_embedding_dim,).

    Author: Ayla Schröder
    """
    # mean computed w/ torch (not numpy) to keep the exact float32 results of earlier versions
    weights = get_categorical_embedding_weights(model, feature_index)
    return torch.from_numpy(weights).mean(dim=0).numpy()
