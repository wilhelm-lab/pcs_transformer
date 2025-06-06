"""method to apply Pytorch evaluation metrics & definition of custom metrics (untill they are moved to dlomix)

Author: Ayla Schröder
"""
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


def apply_eval_metrices_batchwise(
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    eval_metrices_per_batch: dict,
    metric_list: Iterable,
    split: str = "val",
    reduction: str = "mean",
) -> dict:
    """apply evaluation metrices to predicted and actual labels

    This function applies evaluation metrices to the predicted and actual labels.
    add each eval metric output to successively collected values stored in eval_metrices_per_batch
    will later be divided by # of batches.
    currently using pre-defined functions: https://pytorch.org/docs/stable/nn.functional.html

    Args:
        predicted_label (torch.Tensor): predicted labels
        actual_label (torch.Tensor): actual labels
        eval_metrices_per_batch (dict): dictionary to store evaluation metrices
        metric_list (Iterable): list of evaluation metrices to apply
        split (str): split of the dataset, e.g. 'train', 'val', 'test'. Default: 'val'
        reduction (str): reduction method to apply to loss functions
            'none' | 'mean' | 'sum'
            Default: 'mean'
    Returns:
        dict (eval_metrices_per_batch): dictionary with evaluation metrices added

    Author: Ayla Schröder
    """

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
        eval_metrices_per_batch[f"{split}_cosine_sim"] += (
            F.cosine_similarity(predicted_label, actual_label, dim=1).mean().item()
        )  # (used by Gorshkov et al. as loss & metric)

    if "cross_entropy" in metric_list:
        eval_metrices_per_batch[f"{split}_cross_entropy"] += F.cross_entropy(
            predicted_label, actual_label, reduction=reduction
        ).item()

    if "mae" in metric_list:
        eval_metrices_per_batch[f"{split}_mae"] += F.l1_loss(
            predicted_label, actual_label, reduction=reduction
        ).item()

    if "mse" in metric_list:
        eval_metrices_per_batch[f"{split}_mse"] += F.mse_loss(
            predicted_label, actual_label, reduction=reduction
        ).item()  # - (used by most CSPred papers as loss) - the CSs are "independent" --> dis-favours individual dominant proportions

    # TODO add more evaluation metrices

    return eval_metrices_per_batch
