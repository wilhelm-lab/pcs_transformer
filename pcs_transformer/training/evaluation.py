"""methods to initialize & apply Pytorch loss functions & room for definition of custom losses

Author: Ayla Schröder
"""

import numpy as np
import torch.nn as nn


def apply_eval_metrices(
    predicted_label,
    actual_label,
    eval_metrices_per_batch,
    metric_list,
    reduction="mean",
):
    # add each eval metric output to successively collected values stored in eval_metrices_per_batch
    # will later be divided by # of batches
    # https://pytorch.org/docs/stable/nn.functional.html

    euclid_dist = nn.functional.pairwise_distance(predicted_label, actual_label, p=2)
    if "euclid_dist" in metric_list:
        eval_metrices_per_batch["val_euclid_dist"] += euclid_dist.mean().item()
    if "euclid_sim" in metric_list:
        eval_metrices_per_batch["val_euclid_sim"] += (
            (1 - euclid_dist / np.sqrt(2)).mean().item()
        )

    if "cosine_sim" in metric_list:
        # Output of model (csd_prediction) has shape (batch_size, nr_of_charge_states) --> dim=1
        # cause last step of model is calculating mean across seq.
        # cosine similarity of 1 == the same, 0 == orthogonal, -1 == inverse direction
        eval_metrices_per_batch["val_cosine_sim"] += (
            nn.functional.cosine_similarity(predicted_label, actual_label, dim=1)
            .mean()
            .item()
        )  # (used by Gorshkov et al. as loss & metric)

    if "cross_entropy" in metric_list:
        eval_metrices_per_batch["val_cross_entropy"] += (
            nn.functional.cross_entropy(
                predicted_label, actual_label, reduction=reduction
            )
            .mean()
            .item()
        )

    if "mae" in metric_list:
        eval_metrices_per_batch["val_mae"] += (
            nn.functional.l1_loss(predicted_label, actual_label, reduction=reduction)
            .mean()
            .item()
        )

    if "mse" in metric_list:
        eval_metrices_per_batch["val_mse"] += (
            nn.functional.mse_loss(predicted_label, actual_label, reduction=reduction)
            .mean()
            .item()
        )  # - (used by most CSPred papers as loss) - the CSs are "independent" --> dis-favours individual dominant proportions

    # TODO add more evaluation metrices

    return eval_metrices_per_batch
