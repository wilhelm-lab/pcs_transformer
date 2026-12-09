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
    RPSLoss,
    SoftCrossEntropyLoss,
    WassersteinLoss,
    WeightedSumLoss,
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
    "entmax15_fy_loss": Entmax15FenchelYoungLoss,
    # combined loss (CSD): weighted sum of the losses above, see weighted_sum_loss_criterion()
    "weighted_sum_loss": WeightedSumLoss,
    # add more (custom) losses here
}

# CSD losses tied to 1 output normalization (they have no normalization parameter); all other CSD losses get the output
# normalization of the model as parameter `normalization`
FIXED_NORMALIZATION_LOSSES = {
    "soft_cross_entropy_loss": "softmax",
    "entmax15_fy_loss": "entmax15",
}

# default loss setting of CSD (relative) models, chosen by the CSD loss screen (publication 2026, Fig5): cosine loss
# (w/ the default output normalization entmax15, model/output_normalization.py) & gradual multi-CS weighting x2 (labels
# w/ n CSs get weight 2 * (n - 1), see multi_cs_sample_weights()). Used if the config has no loss_method, see
# config_utils.resolve_default_csd_loss(); configs w/ a loss_method keep their (old) weighting defaults (weight 1).
DEFAULT_CSD_LOSS = "cosine_loss"
DEFAULT_CSD_MULTI_CS_WEIGHT = 2.0
DEFAULT_CSD_MULTIMODAL_WEIGHTING = True

WEIGHTED_SUM_LOSS = "weighted_sum_loss"
# losses that can't be a term of the weighted-sum loss (no CSD losses, or the weighted sum itself)
NO_WEIGHTED_SUM_TERMS = ("cross_entropy_loss", "binary_cross_entropy_loss", WEIGHTED_SUM_LOSS)


def initialize_loss_criterion(
    loss_name: str | None,
    loss_params: dict,
    model_flavour: str,
    output_normalization: str | None = None,
) -> torch.nn.Module:
    """Initialize the loss criterion: a torch loss or one of custom_losses (see available_losses).

    For the relative (CSD) flavour, the output normalization of the model (model > output_normalization) is handed to
    the loss as parameter `normalization`, so loss, validation, inference & calibration use the same one. Losses tied to
    1 normalization (FIXED_NORMALIZATION_LOSSES) must match it. "weighted_sum_loss" (CSD only): combined loss, see
    weighted_sum_loss_criterion().

    Args:
        loss_name (str): key of available_losses; None: the default loss of the model flavour (dominant:
            cross_entropy_loss, observed: binary_cross_entropy_loss, relative: DEFAULT_CSD_LOSS = cosine_loss; its
            multi-CS weighting is set in the config, see config_utils.resolve_default_csd_loss())
        loss_params (dict): parameters for the loss class, e.g. reduction; for the relative flavour w/o
            `normalization` (it comes from output_normalization; an identical value is tolerated)
        model_flavour (str): flavour of the model (dominant, observed, relative)
        output_normalization (str, optional): relative flavour: the output normalization of the model, "entmax15" or
            "softmax"; None: entmax15 (the model default). Ignored for the other flavours. Defaults to None.

    Returns:
        criterion (torch.nn.Module): initialized loss function

    Raises:
        NotImplementedError: if the loss function is not implemented
        ValueError: relative flavour: the loss doesn't fit the output normalization of the model; weighted_sum_loss for
            another flavour or w/ invalid terms

    Author: Ayla Schröder
    """

    if loss_name not in available_losses.keys() and loss_name is not None:
        raise NotImplementedError(f"{loss_name} is not available as loss. Choose from: {', '.join(available_losses)}")

    default_loss = available_losses["cross_entropy_loss"]  # for dominant CS
    loss_params = dict(loss_params)
    if loss_name is None:
        loss_params = {"reduction": "none", **loss_params}
    if loss_name == WEIGHTED_SUM_LOSS and model_flavour != "relative":
        raise ValueError(f"{WEIGHTED_SUM_LOSS} is only applicable to CSD (relative) models")
    if model_flavour == "observed":
        default_loss = available_losses["binary_cross_entropy_loss"]
    elif model_flavour == "relative":
        default_loss = available_losses[DEFAULT_CSD_LOSS]
        loss_name = DEFAULT_CSD_LOSS if loss_name is None else loss_name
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
        if loss_name == WEIGHTED_SUM_LOSS:
            return weighted_sum_loss_criterion(loss_params, normalization)
        if "normalization" in inspect.signature(available_losses[loss_name].__init__).parameters:
            loss_params["normalization"] = normalization

    loss_class = available_losses.get(loss_name, default_loss)
    criterion = loss_class(**loss_params)
    print(f"Chosen loss: {loss_class.__name__}")

    return criterion


def weighted_sum_loss_criterion(loss_params: dict, output_normalization: str) -> WeightedSumLoss:
    """Build the combined loss WeightedSumLoss (CSD): sum_i w_i * L_i / s_i, w_i normalized to sum 1.

    Config (loss > loss_params), e.g. soft cross entropy + W1, both contributing equally:

        loss_method: "weighted_sum_loss"
        loss_params:
            reduction: "none"
            terms:
                - loss_method: "soft_cross_entropy_loss"
                  weight: 1
                  scale: 0.10        # typical size of this loss (see below)
                - loss_method: "wasserstein_loss"
                  weight: 1
                  scale: 0.072
                  loss_params: {}    # optional: further parameters of this term (e.g. scale_factor), w/o reduction

    scale: e.g. the training loss at the best epoch of the single-loss model (eval_metrics.csv; stage A, softmax:
    MSE 0.0097, RPS 0.030, cosine 0.033, W1 0.072; entmax15: cosine 0.034, FY 0.052). Soft cross entropy: only its
    reducible part (KL divergence), i.e. minus the mean label entropy (combi40 training data: 0.21 - 0.106 = 0.10); the
    label entropy is a constant w/o gradient.

    Every term is built by initialize_loss_criterion() w/ reduction "none" & the output normalization of the model, so
    all terms share it (soft cross entropy only w/ softmax, entmax15_fy_loss only w/ entmax15).

    Args:
        loss_params (dict): reduction (default "mean") & terms (>= 2; per term: loss_method, scale (> 0, required),
            weight (> 0, default 1) & optional loss_params)
        output_normalization (str): output normalization of the model ("softmax" or "entmax15")

    Returns:
        WeightedSumLoss: the combined loss

    Raises:
        ValueError: < 2 terms, unknown keys, a term w/o scale or a term that can't be part of it (NO_WEIGHTED_SUM_TERMS)

    Author: Ayla Schröder
    """
    params = dict(loss_params)
    reduction = params.pop("reduction", "mean")
    terms = params.pop("terms", None)
    if params:
        raise ValueError(f"unknown loss_params of {WEIGHTED_SUM_LOSS}: {sorted(params)} (allowed: reduction, terms)")
    if not terms or len(terms) < 2:
        raise ValueError(f"{WEIGHTED_SUM_LOSS} needs >= 2 terms in loss_params > terms")

    losses, weights, scales, names = [], [], [], []
    for term in terms:
        term = dict(term)
        name = term.pop("loss_method", None)
        if name is None or name in NO_WEIGHTED_SUM_TERMS:
            raise ValueError(f"invalid loss_method of a {WEIGHTED_SUM_LOSS} term: {name!r}")
        if "scale" not in term:
            raise ValueError(
                f"{WEIGHTED_SUM_LOSS} term {name}: 'scale' (typical size of the loss) is required, the losses differ "
                "a lot in size"
            )
        scales.append(float(term.pop("scale")))
        weights.append(float(term.pop("weight", 1.0)))
        term_params = dict(term.pop("loss_params", None) or {})
        if term:
            raise ValueError(f"unknown keys of {WEIGHTED_SUM_LOSS} term {name}: {sorted(term)}")
        if term_params.pop("reduction", "none") != "none":
            raise ValueError(f"{WEIGHTED_SUM_LOSS} term {name}: set the reduction only for the whole loss")
        losses.append(
            initialize_loss_criterion(
                loss_name=name,
                loss_params={**term_params, "reduction": "none"},
                model_flavour="relative",
                output_normalization=output_normalization,
            )
        )
        names.append(name)

    criterion = WeightedSumLoss(losses=losses, weights=weights, scales=scales, reduction=reduction, names=names)
    print(f"Chosen loss: {criterion}")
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


def multi_cs_sample_weights(
    label: torch.Tensor,
    multimodal_weighting: bool = False,
    multi_cs_weight: float = 1.0,
) -> torch.Tensor | None:
    """Per-sample loss weights of CSD models from the label (not normalized), None = unweighted.

    Number of CSs n: CSs w/ a non-zero label value, as in the evaluation (evaluation_utils.number_diff_cs_of());
    single-CS samples always get weight 1. For a multi_cs_weight w:

    - multimodal_weighting = False: w for every multi-CS sample (n >= 2). As weighted mean (see calc_mean_loss()), the
      multi-CS share of the loss becomes w*p / (w*p + 1 - p) for a multi-CS fraction p (combi40 training data: p = 0.23,
      w = 2 / 3.4 / 4 / 8 -> 37 / 50 / 54 / 70 %).
    - multimodal_weighting = True (gradual): w * (n - 1), i.e. w for 2 CSs, 2w for 3 CSs, 3w for 4 CSs, ... Multi-CS
      share of the loss (combi40 training data: 21.5 % 2-CS, 1.1 % 3-CS, 0.03 % 4-CS labels): w = 2 / 3.2 / 4 / 8 ->
      38 / 50 / 55 / 71 %.
    - w = 1: no weighting, also w/ multimodal_weighting.

    Args:
        label (torch.Tensor): PMF labels, shape (batch_size, nr_of_charge_states)
        multimodal_weighting (bool): gradual weighting by the number of CSs (see above)
        multi_cs_weight (float): weight of multi-CS samples (w/ multimodal_weighting: of 2-CS samples) relative to
            single-CS ones; 1: no weighting

    Returns:
        torch.Tensor | None: weights, shape (batch_size,); None if unweighted (multi_cs_weight = 1)

    Raises:
        ValueError: multi_cs_weight <= 0

    Author: Ayla Schröder
    """
    if multi_cs_weight <= 0:
        raise ValueError(f"multi_cs_weight must be > 0, got {multi_cs_weight}")
    if multi_cs_weight == 1:
        return None
    n_cs = (label > 0).sum(dim=1)
    if multimodal_weighting:
        return torch.where(n_cs > 1, float(multi_cs_weight) * (n_cs - 1), 1.0).to(label.dtype)
    return torch.where(n_cs > 1, float(multi_cs_weight), 1.0).to(label.dtype)


def calc_mean_loss(
    prediction: torch.Tensor,
    label: torch.Tensor,
    criterion: torch.nn.Module,
    loss_percentile_excl_from_mean: float | None = None,
    multimodal_weighting: bool = False,
    return_trimmed: bool = False,
    sample_sequences: torch.Tensor | None = None,
    multi_cs_weight: float = 1.0,
) -> Tuple[torch.Tensor, dict]:
    """
    Calculate mean loss with optional percentile trimming and optional sample weighting (multi-CS weight, gradual w/
    multimodal weighting, see multi_cs_sample_weights()). Both require the loss criterion to be instantiated with
    parameter `reduction` = "none".

    Weighted: weighted mean, the weights normalized to sum 1 over the (untrimmed) samples, so the size of the loss & its
    gradient (& w/ it the effective learning rate) stays comparable to the unweighted mean; only the share of the
    multi-CS samples changes.

    Args:
        prediction (torch.Tensor): shape (batch_size, nr_of_charge_states)
        label (torch.Tensor): PMF labels, same shape as prediction
        criterion (torch.nn.Module): loss function
        loss_percentile_excl_from_mean (float, optional): percentile of worst losses to exclude
        multimodal_weighting (bool): gradual weighting by the number of CSs: multi_cs_weight * (number of CSs - 1)
        return_trimmed (bool): whether to return trimmed samples
        sample_sequences (torch.Tensor, optional): sequences corresponding to samples, shape (batch_size, seq_length),
            only needed for logging in case of return_trimmed = True
        multi_cs_weight (float): weight of multi-CS samples (w/ multimodal_weighting: of 2-CS samples) relative to
            single-CS ones; 1: no weighting

    Returns:
        torch.Tensor:
            mean loss
        trimmed : dict | None
            Dict with keys: prediction, label, loss (only if return_trimmed=True)

    Author: Ayla Schröder
    """
    # aggretation status depends on `reduction` parameter
    loss = calc_loss(prediction, label, criterion)

    needs_per_sample = loss_percentile_excl_from_mean is not None or multi_cs_weight != 1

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

    # optional sample weighting (multi-CS weight, gradual w/ multimodal_weighting), on the labels left after trimming
    weights = multi_cs_sample_weights(label, multimodal_weighting, multi_cs_weight)
    if weights is not None:
        weights = weights / weights.sum()  # normalized AFTER trimming: weighted mean
        return (weights * loss).sum(), trimmed

    # no weighting, but trimming (e.g. during dom. CS training) OR neither
    return loss.mean(), trimmed
