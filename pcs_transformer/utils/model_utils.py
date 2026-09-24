"""Utility functions for loading a trained PrecursorChargeStateTransformerEncoder, inspecting
its metadata embeddings and running a single forward pass.

Author: Ayla Schröder
"""

from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from ..model.pcs_transformer_encoder import PrecursorChargeStateTransformerEncoder
from .config_utils import load_n_parse_config, model_kwargs_from_config
from .loss_utils import calc_loss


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
    cat_meta_emb = model.metadata_categorical_embedding_layers
    return cat_meta_emb[feature_index].weight.mean(dim=0).detach().cpu().numpy()


def _forward_and_score_batch(
    pcs_transformer_encoder: torch.nn.Module,
    seq: torch.Tensor,
    label: torch.Tensor,
    criterion: torch.nn.Module,
    scalar_metadata_tensors: Iterable | None,
    categorical_metadata_tensors: Iterable | None,
    provided_cat_meta_embedding: dict | None,
    best_dense_meta: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one forward pass + per-sequence loss on an already-assembled batch.

    Factored out of inference_utils.model_inference()'s per-batch loop so callers that build
    batches without going through a dlomix ChargeStateDataset (e.g.
    calibration_utils.pid_calibration()'s candidate-PID tiling) can reuse the exact same
    forward/loss logic instead of duplicating it. It only does inference: no evaluation metrics.

    Args:
        pcs_transformer_encoder (torch.nn.Module): trained model.
        seq (torch.Tensor): token ids, shape (batch_size, seq_length), already on device.
        label (torch.Tensor): labels, batch dim matching seq, already on device.
        criterion (torch.nn.Module): loss function, must be initialized with reduction="none" to get
            one loss value per sequence (see loss_utils.initialize_loss_criterion).
        scalar_metadata_tensors (Iterable, optional): see
            PrecursorChargeStateTransformerEncoder.forward.
        categorical_metadata_tensors (Iterable, optional): see
            PrecursorChargeStateTransformerEncoder.forward.
        provided_cat_meta_embedding (dict, optional): see
            PrecursorChargeStateTransformerEncoder.forward.
        best_dense_meta (torch.Tensor, optional): fused metadata representation shared by the
            whole batch; if given, bypasses the categorical/scalar embedding path entirely.

    Returns:
        tuple: (logits, loss) - the raw model output for the batch, shape (batch_size, num_charges),
            and the loss per sequence, shape (batch_size,). The loss is the one defined by
            `criterion`, always over the whole batch: no loss trimming and no loss weighting.

    Author: Ayla Schröder
    """
    if best_dense_meta is None:
        charge_prediction = pcs_transformer_encoder(
            src=seq,
            list_of_scalar_meta_tensors=scalar_metadata_tensors,
            list_of_categorical_meta_tensors=categorical_metadata_tensors,
            provided_cat_meta_embedding=provided_cat_meta_embedding
            if provided_cat_meta_embedding is not None and len(provided_cat_meta_embedding) > 0
            else None,
        )
    else:
        batch_size = seq.shape[0]
        charge_prediction = pcs_transformer_encoder(
            src=seq,
            provided_dense_metadata=best_dense_meta.unsqueeze(0).expand(batch_size, -1),
        )

    # loss: 1 value per sequence;
    # * always return the WHOLE loss distribution (no loss trimming)
    # * no loss weighting during inference
    loss, _ = calc_loss(
        charge_prediction,
        label,
        criterion,
        loss_percentile_excl_from_mean=None,
        multimodal_weighting=False,
    )

    return charge_prediction, loss
