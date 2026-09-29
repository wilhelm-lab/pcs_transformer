"""methods to initialize & apply Pytorch loss functions

Author: Ayla Schröder
"""

from typing import Tuple

import torch
import torch.nn as nn

from .custom_losses import (
    AdjustedKLDivLoss,
    AdjustedMAELoss,
    AdjustedMSELoss,
    CosineLoss,
    CRPS_RootCosineLoss,
    CRPSLoss,
    EuclideanDistanceLoss,
    JSDivergenceLoss,
    KLMSELoss,
    KLRootCosineLoss,
    RootCosineDistance,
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
    "kl_div_loss": AdjustedKLDivLoss,
    "kl_mse_loss": KLMSELoss,
    "root_cosine_loss": RootCosineDistance,
    "cosine_loss": CosineLoss,  # custom loss, analogous to Gorshkov et al. 2024
    "soft_cross_entropy_loss": SoftCrossEntropyLoss,
    "kl_root_cos_loss": KLRootCosineLoss,
    "wasserstein_loss": WassersteinLoss,
    "js_div_loss": JSDivergenceLoss,
    "crps_loss": CRPSLoss,
    "wasserstein_root_cosine_loss": WassersteinRootCosineLoss,
    "crps_root_cosine_loss": CRPS_RootCosineLoss,
    "wasserstein_js_div_loss": Wasserstein_JSDivergenceLoss,
    # add more (custom) losses here
}


def initialize_loss_criterion(loss_name: str, loss_params: str, model_flavour: str) -> torch.nn.Module:
    """initialize loss criterion

    currently using pre-defined functions: https://pytorch.org/docs/stable/nn.html#loss-functions

    Args:
        loss_name (str): name of the loss function to be used
        loss_params (dict): parameters for the loss function
        model_flavour (str): flavour of the model (dominant, observed, relative)

    Returns:
        criterion (torch.nn.Module): initialized loss function

    Raises:
        NotImplementedError: if the loss function is not implemented
        ValueError: if the model flavour is not one of the predefined ones

    Author: Ayla Schröder
    """

    if loss_name not in available_losses.keys() and loss_name is not None:
        raise NotImplementedError(
            f"{loss_name} is not available as loss. Choose from: {', '.join(available_losses.keys().to_list())}"
        )

    default_loss = available_losses["cross_entropy_loss"]  # for dominant CS
    if loss_name is None:
        loss_params = {"reduction": "none", **loss_params}
    if model_flavour == "observed":
        default_loss = available_losses["binary_cross_entropy_loss"]
    elif model_flavour == "relative":
        default_loss = available_losses["crps_loss"]
        if loss_name is None:
            loss_params = {"reduction": "none", "normalization": "entmax", **loss_params}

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
    instantiaiton of loss criterion.

    Args:
        prediction (torch.Tensor): shape (batch_size, nr_of_charge_states)
        label (torch.Tensor): PMF labels, same shape as prediction
        criterion (torch.nn.Module): loss function

    Returns:
        torch.Tensor:
            Loss value(s) as defined via parameter `reduction` during instantiaiton of loss criterion.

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
        multimodal_weighting (bool): whether to up-weight multimodal samples
        max_weight (float): cap for multimodal weights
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

    if loss_percentile_excl_from_mean is not None or multimodal_weighting:
        print("Trimming and/or weighting results in return of mean loss, independent of value of criterion.reduction!")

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
        # number of active modes (robust to soft PMFs)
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
