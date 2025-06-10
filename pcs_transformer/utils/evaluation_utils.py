"""method to apply Pytorch evaluation metrics & definition of custom metrics (untill they are moved to dlomix)

Author: Ayla Schröder
"""
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


def masked_mean_squared_error(
    predicted_label: torch.Tensor, actual_label: torch.Tensor
) -> torch.Tensor:
    """efficient re-implementation of dlomix' adjusted_mean_squared_error, but batch-wise

    For two vectors, discard those components that
    are 0 in both vectors and compute the mean
    squared error for the adjusted vector.

    Args:
        predicted_label (torch.Tensor): batch of predicted labels, shape: (batchsize, label vector size)
        actual_label (torch.Tensor): batch of actual labels, shape: (batchsize, label vector size)

    Returns:
        torch.Tensor: sequence-wise masked mean squared error, shape: (batchsize,)

    Author:
        Ayla Schröder
    """
    # Calculate squared errors
    squared_errors = F.mse_loss(predicted_label, actual_label, reduction="none")

    # Create a mask for elements that are not both zero
    # for torch you can use numpy logic!
    zero_mask = (predicted_label != 0) & (actual_label != 0)

    # Apply the mask to ignore zero entries in mean calculation
    masked_errors = squared_errors * zero_mask
    count_non_zero = zero_mask.sum(dim=1)

    masked_mean_squared_error = masked_errors.sum(dim=1) / (
        count_non_zero + 1e-8
    )  # Avoid division by zero

    return masked_mean_squared_error


def masked_mean_absolute_error(
    predicted_label: torch.Tensor, actual_label: torch.Tensor
) -> torch.Tensor:
    """efficient re-implementation of dlomix' adjusted_mean_absolute_error, but batch-wise

    For two vectors, discard those components that
    are 0 in both vectors and compute the mean
    absolute error for the adjusted vector.

    predicted_label (torch.Tensor): batch of predicted labels, shape: (batchsize, label vector size)
        actual_label (torch.Tensor): batch of actual labels, shape: (batchsize, label vector size)

    Returns:
        torch.Tensor: sequence-wise masked mean absolute error, shape: (batchsize,)

    Author:
        Ayla Schröder
    """
    # Calculate absolute errors
    abs_errors = F.l1_loss(predicted_label, actual_label, reduction="none")

    # Create a mask for elements that are not both zero
    # for torch you can use numpy logic!
    zero_mask = (predicted_label != 0) & (actual_label != 0)

    # Apply the mask to ignore zero entries in mean calculation
    masked_errors = abs_errors * zero_mask
    count_non_zero = zero_mask.sum(dim=1)

    masked_mean_absolute_error = masked_errors.sum(dim=1) / (
        count_non_zero + 1e-8
    )  # Avoid division by zero

    return masked_mean_absolute_error


def apply_eval_metrices_batchwise(
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    eval_metrices_per_batch: dict,
    metric_list: Iterable,
    split: str = "val",
) -> dict:
    """apply evaluation metrices to predicted and actual labels

    This function applies evaluation metrices to the predicted and actual labels.
    Batch-wise, add each eval metric output (mean per batch) to successively collected values stored in eval_metrices_per_batch
    will later be divided by # of batches.
    currently using pre-defined functions: https://pytorch.org/docs/stable/nn.functional.html

    Args:
        predicted_label (torch.Tensor): predicted labels
        actual_label (torch.Tensor): actual labels
        eval_metrices_per_batch (dict): dictionary to store evaluation metrices
        metric_list (Iterable): list of evaluation metrices to apply
        split (str): split of the dataset, e.g. 'train', 'val', 'test'. Default: 'val'
    Returns:
        dict (eval_metrices_per_batch): dictionary with summed-up batch-wise mean per evaluation metrices

    Author: Ayla Schröder
    """

    # returns 1 value per sequence --> calc mean
    euclid_dist = F.pairwise_distance(predicted_label, actual_label, p=2)
    if "euclid_dist" in metric_list:
        eval_metrices_per_batch[f"{split}_euclid_dist"] += euclid_dist.mean().item()
    if "euclid_sim" in metric_list:
        eval_metrices_per_batch[f"{split}_euclid_sim"] += (
            (1 - euclid_dist / np.sqrt(2)).mean().item()
        )

    if "cosine_sim" in metric_list:
        # Output of model (csd_prediction) has shape (batch_size, nr_of_charge_states) --> dim=1
        # cause last step of model is calculating mean across seq.
        # cosine similarity of 1 == the same, 0 == orthogonal, -1 == inverse direction
        # returns 1 value per sequence --> calc mean
        eval_metrices_per_batch[f"{split}_cosine_sim"] += (
            F.cosine_similarity(predicted_label, actual_label, dim=1).mean().item()
        )  # (used by Gorshkov et al. as loss & metric)

    if "cross_entropy" in metric_list:
        # CrossEntropyLoss expects only the index of the dominant class for the label, the prediction is the raw logits
        class_indices = torch.argmax(actual_label, dim=1)
        # here, reduction "mean" returns single value for the whole batch ('mean': the sum of the output will be divided by the number of elements in the output)
        eval_metrices_per_batch[f"{split}_cross_entropy"] += F.cross_entropy(
            predicted_label, class_indices, reduction="mean"
        ).item()

    # MAE & MSE: reduction "mean" returns single value for the whole batch, but reduction "none" returns a tensor with the same shape as the input
    # --> unclear in which order mean ins calculated ('mean': the sum of the output will be divided by the number of elements in the output)
    # do mean calc. outside
    if "mae" in metric_list:
        eval_metrices_per_batch[f"{split}_mae"] += (
            torch.mean(
                F.l1_loss(predicted_label, actual_label, reduction="none"), dim=1
            )
            .mean()
            .item()
        )

    # returns mean value per batch
    if "mse" in metric_list:
        eval_metrices_per_batch[f"{split}_mse"] += (
            torch.mean(
                F.mse_loss(predicted_label, actual_label, reduction="none"), dim=1
            )
            .mean()
            .item()
        )  # - (used by most CSPred papers as loss) - the CSs are "independent" --> dis-favours individual dominant proportions

    # dlomix' adjusted_mean_squared_error & adjusted_mean_absolute_error are for a single sequence
    # the 2 methods below are efficient batch-wise re-implementations of these 2 metrics
    if "masked_mse" in metric_list:
        eval_metrices_per_batch[f"{split}_masked_mse"] += (
            masked_mean_squared_error(predicted_label, actual_label).mean().item()
        )

    if "masked_mae" in metric_list:
        eval_metrices_per_batch[f"{split}_masked_mae"] += (
            masked_mean_absolute_error(predicted_label, actual_label).mean().item()
        )

    # TODO add more evaluation metrices
    #

    return eval_metrices_per_batch
