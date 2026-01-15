"""methods to initialize & apply Pytorch loss functions

Author: Ayla Schröder
"""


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
    RootCosineSimilarity,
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
    "root_cosine_similarity_loss": RootCosineSimilarity,
    "cosine_similarity_loss": CosineLoss,  # custom loss, analogous to Gorshkov et al. 2024
    "soft_cross_entropy_loss": SoftCrossEntropyLoss,
    "kl_root_cos_loss": KLRootCosineLoss,
    "wasserstein_loss": WassersteinLoss,
    "js_div_loss": JSDivergenceLoss,
    "crps_loss": CRPSLoss,
    "wasserstein_root_cosine_loss": WassersteinRootCosineLoss,
    "crps_root_cosine_loss": CRPS_RootCosineLoss,
    "wasserstein_js_div_loss": Wasserstein_JSDivergenceLoss,
    # TODO add more (custom) losses here
}


def initialize_loss_criterion(
    loss_name: str, loss_params: str, model_flavour: str
) -> torch.nn.Module:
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
    if model_flavour == "observed":
        default_loss = available_losses["binary_cross_entropy_loss"]
    elif model_flavour == "relative":
        default_loss = available_losses["mse_loss"]

    loss_class = available_losses.get(loss_name, default_loss)
    criterion = loss_class(**loss_params)
    print(f"Chosen loss: {loss_class.__name__}")

    return criterion


def calc_loss(
    prediction: torch.Tensor,
    label: torch.Tensor,
    criterion: torch.nn.Module,
    loss_percentile_excl_from_mean: float | None = None,
    multimodal_weighting: bool = False,
    max_weight: float = 4.0,
) -> torch.Tensor:
    """
    Calculate loss with optional percentile trimming and optional multimodality weighting.

    Args:
        prediction (torch.Tensor): shape (batch_size, nr_of_charge_states)
        label (torch.Tensor): PMF labels, same shape as prediction
        criterion (torch.nn.Module): loss function
        loss_percentile_excl_from_mean (float, optional): percentile of worst losses to exclude
        multimodal_weighting (bool): whether to up-weight multimodal samples
        max_weight (float): cap for multimodal weights

    Returns:
        torch.Tensor: scalar loss

    Author: Ayla Schröder
    """

    # --- compute per-sample loss ---
    if isinstance(criterion, nn.CrossEntropyLoss):
        class_indices = torch.argmax(label, dim=1)
        loss = criterion(prediction, class_indices)
    else:
        loss = criterion(prediction, label)

    needs_per_sample = (
        loss_percentile_excl_from_mean is not None or multimodal_weighting
    )

    if needs_per_sample and criterion.reduction != "none":
        raise ValueError(
            "Trimming and/or weighting require criterion.reduction == 'none'."
        )

    # optional trimming (based on RAW loss)
    if loss_percentile_excl_from_mean is not None:
        upper = torch.quantile(loss, 1 - loss_percentile_excl_from_mean)
        mask = loss <= upper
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
        return (weights * loss).sum()

    # no weighting
    return (
        loss.mean() if ((loss.ndim > 0) and (criterion.reduction == "mean")) else loss
    )
