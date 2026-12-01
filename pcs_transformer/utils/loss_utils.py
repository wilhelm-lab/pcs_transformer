"""methods to initialize & apply Pytorch loss functions

Author: Ayla Schröder
"""

import inspect
from typing import Tuple

import torch
import torch.nn as nn

from ..model.output_normalization import DEFAULT_CSD_OUTPUT_NORMALIZATION, canonical_output_normalization
from .custom_losses import (
    AdjustedMAELoss,
    AdjustedMSELoss,
    CosineLoss,
    Entmax15FenchelYoungLoss,
    EuclideanDistanceLoss,
    JSDivergenceLoss,
    RootCosineDistance,
    RPS_RootCosineLoss,
    RPSLoss,
    SoftCrossEntropyLoss,
    Wasserstein_JSDivergenceLoss,
    WassersteinLoss,
    WassersteinRootCosineLoss,
)

available_losses = {
    "cross_entropy_loss": nn.CrossEntropyLoss,  # for dom. CS
    "binary_cross_entropy_loss": nn.BCELoss,  # for obs. CSs, TODO not yet tried
    "mse_loss": AdjustedMSELoss,
    "mae_loss": AdjustedMAELoss,
    "euclidean_distance_loss": EuclideanDistanceLoss,
    "root_cosine_loss": RootCosineDistance,
    "cosine_loss": CosineLoss,  # custom loss, analogous to Gorshkov et al. 2024
    "soft_cross_entropy_loss": SoftCrossEntropyLoss,
    "wasserstein_loss": WassersteinLoss,
    "js_div_loss": JSDivergenceLoss,
    "rps_loss": RPSLoss,
    "wasserstein_root_cosine_loss": WassersteinRootCosineLoss,
    "rps_root_cosine_loss": RPS_RootCosineLoss,
    "wasserstein_js_div_loss": Wasserstein_JSDivergenceLoss,
    "entmax15_fy_loss": Entmax15FenchelYoungLoss,
    # add more (custom) losses here
}

# CSD losses tied to 1 output normalization (they have no normalization parameter); all other CSD losses get the output
# normalization of the model as parameter `normalization`
FIXED_NORMALIZATION_LOSSES = {
    "soft_cross_entropy_loss": "softmax",
    "entmax15_fy_loss": "entmax15",
}


def initialize_loss_criterion(
    loss_name: str | None,
    loss_params: dict,
    model_flavour: str,
    output_normalization: str | None = None,
) -> torch.nn.Module:
    """Initialize the loss criterion: a torch loss or one of custom_losses (see available_losses).

    For the relative (CSD) flavour, the output normalization of the model (model > output_normalization) is handed to
    the loss as parameter `normalization`, so loss, validation, inference & calibration use the same one. Losses tied to
    1 normalization (FIXED_NORMALIZATION_LOSSES) must match it.

    Args:
        loss_name (str): key of available_losses; None: the default loss of the model flavour (dominant:
            cross_entropy_loss, observed: binary_cross_entropy_loss, relative: rps_loss)
        loss_params (dict): parameters for the loss class, e.g. reduction; for the relative flavour w/o
            `normalization` (it comes from output_normalization; an identical value is tolerated)
        model_flavour (str): flavour of the model (dominant, observed, relative)
        output_normalization (str, optional): relative flavour: the output normalization of the model, "entmax15" or
            "softmax"; None: entmax15 (the model default). Ignored for the other flavours. Defaults to None.

    Returns:
        criterion (torch.nn.Module): initialized loss function

    Raises:
        NotImplementedError: if the loss function is not implemented
        ValueError: relative flavour: the loss doesn't fit the output normalization of the model

    Author: Ayla Schröder
    """

    if loss_name not in available_losses.keys() and loss_name is not None:
        raise NotImplementedError(f"{loss_name} is not available as loss. Choose from: {', '.join(available_losses)}")

    default_loss = available_losses["cross_entropy_loss"]  # for dominant CS
    loss_params = dict(loss_params)
    if loss_name is None:
        loss_params = {"reduction": "none", **loss_params}
    if model_flavour == "observed":
        default_loss = available_losses["binary_cross_entropy_loss"]
    elif model_flavour == "relative":
        default_loss = available_losses["rps_loss"]
        loss_name = "rps_loss" if loss_name is None else loss_name
        normalization = canonical_output_normalization(output_normalization) or DEFAULT_CSD_OUTPUT_NORMALIZATION
        given = canonical_output_normalization(loss_params.pop("normalization", None))
        if given is not None and given != normalization:
            raise ValueError(
                f"loss_params normalization {given!r} differs from the output normalization of the model "
                f"{normalization!r} - set it only once, as model > output_normalization"
            )
        fixed = FIXED_NORMALIZATION_LOSSES.get(loss_name)
        if fixed is not None and fixed != normalization:
            raise ValueError(f"{loss_name} needs the output normalization {fixed!r}, the model has {normalization!r}")
        if "normalization" in inspect.signature(available_losses[loss_name].__init__).parameters:
            loss_params["normalization"] = normalization

    loss_class = available_losses.get(loss_name, default_loss)
    criterion = loss_class(**loss_params)
    print(f"Chosen loss: {loss_class.__name__}")

    return criterion


def calc_loss(
    prediction: torch.Tensor,
    label: torch.Tensor,
    criterion: torch.nn.Module,
) -> torch.Tensor:
    """
    Calculate loss, returns loss either per sequence or aggregated, as defined via parameter `reduction` during
    instantiation of loss criterion.

    Args:
        prediction (torch.Tensor): shape (batch_size, nr_of_charge_states)
        label (torch.Tensor): PMF labels, same shape as prediction
        criterion (torch.nn.Module): loss function

    Returns:
        torch.Tensor:
            Loss value(s) as defined via parameter `reduction` during instantiation of loss criterion.

    Author: Ayla Schröder
    """
    if isinstance(criterion, nn.CrossEntropyLoss):
        class_indices = torch.argmax(label, dim=1)
        loss = criterion(prediction, class_indices)
    else:
        loss = criterion(prediction, label)

    return loss


def calc_mean_loss(
    prediction: torch.Tensor,
    label: torch.Tensor,
    criterion: torch.nn.Module,
    loss_percentile_excl_from_mean: float | None = None,
    multimodal_weighting: bool = False,
    max_weight: float = 4.0,
    return_trimmed: bool = False,
    sample_sequences: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, dict]:
    """
    Calculate mean loss with optional percentile trimming and optional multimodality weighting.
    Both of these cases require the loss criterion to be instantiated with parameter `reduction` = "none".

    Args:
        prediction (torch.Tensor): shape (batch_size, nr_of_charge_states)
        label (torch.Tensor): PMF labels, same shape as prediction
        criterion (torch.nn.Module): loss function
        loss_percentile_excl_from_mean (float, optional): percentile of worst losses to exclude
        multimodal_weighting (bool): whether to up-weight multimodal samples (CSD w/ several observed CS): weight
            sqrt(number of CSs in the label), normalized to sum 1 over the (untrimmed) samples
        max_weight (float): cap for multimodal weights (sqrt(6) ~ 2.45 for 6 CSs, so the default 4 never applies)
        return_trimmed (bool): whether to return trimmed samples
        sample_sequences (torch.Tensor, optional): sequences corresponding to samples, shape (batch_size, seq_length),
            only needed for logging in case of return_trimmed = True

    Returns:
        torch.Tensor:
            mean loss
        trimmed : dict | None
            Dict with keys: prediction, label, loss (only if return_trimmed=True)

    Author: Ayla Schröder
    """
    # aggretation status depends on `reduction` parameter
    loss = calc_loss(prediction, label, criterion)

    needs_per_sample = loss_percentile_excl_from_mean is not None or multimodal_weighting

    if needs_per_sample and criterion.reduction != "none":
        raise ValueError("Trimming and/or weighting require criterion.reduction == 'none'.")

    # optional trimming (based on RAW loss)
    trimmed = None
    if loss_percentile_excl_from_mean is not None:
        upper = torch.quantile(loss, 1 - loss_percentile_excl_from_mean)
        mask = loss <= upper

        if return_trimmed:
            # save the trimmed samples for logging
            trimmed_mask = ~mask
            if trimmed_mask.any():
                trimmed = {
                    "prediction": prediction[trimmed_mask].detach().cpu(),
                    "label": label[trimmed_mask].detach().cpu(),
                    "loss": loss[trimmed_mask].detach().cpu(),
                    "sequence": sample_sequences[trimmed_mask].detach().cpu() if sample_sequences is not None else None,
                }
        # apply trimming
        loss = loss[mask]
        label = label[mask]

    # optional multimodality weighting
    if multimodal_weighting:
        # number of CSs in the label
        n_modes = (label > 0).sum(dim=1)

        # sublinear + capped weighting
        weights = torch.sqrt(n_modes.float())
        weights = torch.clamp(weights, max=max_weight)

        # normalize weights AFTER trimming
        weights = weights / weights.sum()

        # equivalent to mean per batch
        return (weights * loss).sum(), trimmed

    # no weighting, but trimming (e.g. during dom. CS training) OR neither
    return loss.mean(), trimmed
