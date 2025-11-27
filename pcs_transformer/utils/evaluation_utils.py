"""method to apply Pytorch evaluation metrics & definition of custom metrics (untill they are moved to dlomix)

Author: Ayla Schröder
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchmetrics.classification import (
    BinaryMatthewsCorrCoef,
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
    MulticlassMatthewsCorrCoef,
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassSpecificity,
    MultilabelAccuracy,
    MultilabelF1Score,
    MultilabelMatthewsCorrCoef,
    MultilabelPrecision,
    MultilabelRecall,
    MultilabelSpecificity,
)
from torchmetrics.regression import JensenShannonDivergence, PearsonCorrCoef


# dlomix' adjusted_mean_squared_error & adjusted_mean_absolute_error don't allow calculation per sequence
# the 2 methods below are more efficient re-implementations of these 2 metrics - no reduction is applied
# TODO integrate reduction parameter
def masked_mean_squared_error(
    predicted_label: torch.Tensor, actual_label: torch.Tensor
) -> torch.Tensor:
    """more efficient re-implementation of dlomix' adjusted_mean_squared_error, but per sequence (no reduction)

    For two vectors, compute the squared errors (using the torch function w/o reduction), then mask those components that are 0 in both vectors and calc. mean for adjusted vector.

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
    """more efficient re-implementation of dlomix' adjusted_mean_absolute_error, but per sequence (no reduction)

    For two vectors, compute the absolute errors (using the torch function w/o reduction), then mask those components that are 0 in both vectors and calc. mean for adjusted vector.

    Args:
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


def upscaled_mean_absolute_error(
    predicted_label: torch.Tensor, actual_label: torch.Tensor, scale_factor=100.0
) -> torch.Tensor:
    """Upscaled Mean Absolute Error (MAE) calculation.

    This function computes the Mean Absolute Error (MAE) between the predicted and actual labels after scaling both by a specified factor.

    Args:
        predicted_label (torch.Tensor): batch of predicted labels, shape: (batchsize, label vector size)
        actual_label (torch.Tensor): batch of actual labels, shape: (batchsize, label vector size)
        scale_factor (float, optional): Factor by which to scale the prediction & label. Defaults to 100.0.

    Returns:
        torch.Tensor: sequence-wise upscaled mean absolute error, shape: (batchsize,)
    """
    # Scale predictions and actual labels
    predicted_label_sc = predicted_label * scale_factor
    actual_label_sc = actual_label * scale_factor

    # Calculate absolute errors
    abs_errors = F.l1_loss(predicted_label_sc, actual_label_sc, reduction="none")

    # Calculate mean absolute error per sequence
    upscaled_mae = torch.mean(abs_errors, dim=1)

    return upscaled_mae


def upscaled_mean_squared_error(
    predicted_label: torch.Tensor, actual_label: torch.Tensor, scale_factor=100.0
) -> torch.Tensor:
    """Upscaled Mean Squared Error (MSE) calculation.

    This function computes the Mean Squared Error (MSE) between the predicted and actual labels after scaling both by a specified factor.

    Args:
        predicted_label (torch.Tensor): batch of predicted labels, shape: (batchsize, label vector size)
        actual_label (torch.Tensor): batch of actual labels, shape: (batchsize, label vector size)
        scale_factor (float, optional): Factor by which to scale the prediction & label. Defaults to 100.0.

    Returns:
        torch.Tensor: sequence-wise upscaled mean squared error, shape: (batchsize,)
    """

    # Scale predictions and actual labels
    predicted_label_sc = predicted_label * scale_factor
    actual_label_sc = actual_label * scale_factor

    # Calculate squared errors
    squared_errors = F.mse_loss(predicted_label_sc, actual_label_sc, reduction="none")

    # Calculate mean squared error per sequence
    upscaled_mse = torch.mean(squared_errors, dim=1)

    return upscaled_mse


def spectral_distance(y_true, y_pred):
    """Spectral distance metric.

    Function copied from dlomix, but adjusted to work with our CSD vectors

    Calculates the spectral distance between true and predicted intensity vectors.
    The spectral distance is a metric for comparing the similarity between two intensity vectors.

    Normalized spectral angles between true and pred vectors

    > arccos(1*1 + 0*0) = 0 -> SL = 0 -> high correlation

    > arccos(0*1 + 1*0) = pi/2 -> SL = 1 -> low correlation

    """

    # Cast to float32
    y_true = y_true.float()
    y_pred = y_pred.float()

    # Small epsilon for numerical stability
    eps = torch.finfo(torch.float32).eps

    # L2-normalized vectors
    pred_norm = torch.nn.functional.normalize(y_pred + eps, p=2, dim=-1)
    true_norm = torch.nn.functional.normalize(y_true + eps, p=2, dim=-1)

    # Dot product
    product = torch.sum(pred_norm * true_norm, dim=1)

    # Clip to valid arccos range
    product = torch.clamp(product, -1.0 + eps, 1.0 - eps)

    # Spectral angle
    arccos = torch.acos(product)

    # Return normalized distance
    return 2 * arccos / np.pi


def spectral_angle(y_true, y_pred):
    return 1 - spectral_distance(y_true, y_pred)


def masked_spectral_distance(y_true, y_pred):
    """Masked spectral distance metric.

    Function copied from dlomix, but adjusted to work with our CSD vectors

    Calculates the masked spectral distance between true and predicted intensity vectors.
    The masked spectral distance is a metric for comparing the similarity between two intensity vectors.

    Masked, normalized spectral angles between true and pred vectors

    > arccos(1*1 + 0*0) = 0 -> SL = 0 -> high correlation

    > arccos(0*1 + 1*0) = pi/2 -> SL = 1 -> low correlation

    """

    # Cast to float32
    y_true = y_true.float()
    y_pred = y_pred.float()

    # Small epsilon for numerical stability
    eps = torch.finfo(torch.float32).eps

    # Masked vectors
    pred_masked = ((y_true + 1) * y_pred) / (y_true + 1 + eps)
    true_masked = ((y_true + 1) * y_true) / (y_true + 1 + eps)

    # L2-normalized vectors
    pred_norm = torch.nn.functional.normalize(pred_masked + eps, p=2, dim=-1)
    true_norm = torch.nn.functional.normalize(true_masked + eps, p=2, dim=-1)

    # Dot product
    product = torch.sum(pred_norm * true_norm, dim=1)

    # Clip to valid arccos range
    product = torch.clamp(product, -1.0 + eps, 1.0 - eps)

    # Spectral angle
    arccos = torch.acos(product)

    # Return normalized distance
    return 2 * arccos / np.pi


def masked_spectral_angle(y_true, y_pred):
    return 1 - masked_spectral_distance(y_true, y_pred)


def apply_eval_metrics_per_seq(
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    eval_metrics_per_seq: dict,
    device: torch.device,
) -> dict:
    """apply evaluation metrics to predicted and actual labels. Per metric, returns 1 value per sequence/entry of the input tensors

    This method can be called once per batch or on a whole dataset.

    Args:
        predicted_label (torch.Tensor): predicted labels
        actual_label (torch.Tensor): actual labels
        eval_metrics_per_seq (dict): dictionary to store evaluation metrics
        device (torch.device): device where the tensors are
    Returns:
        dict (eval_metrics_per_seq): dictionary with sequence-wise values per evaluation metric

    Author: Ayla Schröder
    """

    # returns 1 value per sequence
    euclid_dist = F.pairwise_distance(predicted_label, actual_label, p=2)
    if "euclid_dist" in eval_metrics_per_seq.keys():
        eval_metrics_per_seq["euclid_dist"].append(euclid_dist)
    if "euclid_sim" in eval_metrics_per_seq.keys():
        eval_metrics_per_seq["euclid_sim"].append(1 - euclid_dist / np.sqrt(2))

    if "cosine_sim" in eval_metrics_per_seq.keys():
        # Output of model (csd_prediction) has shape (batch_size, nr_of_charge_states) --> dim=1
        # cause last step of model is calculating mean across seq.
        # cosine similarity of 1 == the same, 0 == orthogonal, -1 == inverse direction
        # returns 1 value per sequence
        eval_metrics_per_seq["cosine_sim"].append(
            F.cosine_similarity(predicted_label, actual_label, dim=1)
        )  # (used by Gorshkov as loss & metric)

    if "cross_entropy" in eval_metrics_per_seq.keys():
        # reduction "none" returns 1 value per sequence
        # CrossEntropyLoss expects only the index of the dominant class for the label, the prediction is the raw logits
        class_indices = torch.argmax(actual_label, dim=1)
        eval_metrics_per_seq["cross_entropy"].append(
            F.cross_entropy(predicted_label, class_indices, reduction="none")
        )

    # MAE & MSE: reduction "mean" returns single value for the whole batch ('mean': the sum of the output will be divided by the number of elements in the output)
    # reduction "none" returns a value for each charge state per sequence in the batch --> need to calc mean
    if "mae" in eval_metrics_per_seq.keys():
        eval_metrics_per_seq["mae"].append(
            torch.mean(
                F.l1_loss(predicted_label, actual_label, reduction="none"), dim=1
            )
        )  # - suggested by MW

    if "mse" in eval_metrics_per_seq.keys():
        eval_metrics_per_seq["mse"].append(
            torch.mean(
                F.mse_loss(predicted_label, actual_label, reduction="none"), dim=1
            )
        )  # - (used by most CSPred papers as loss) - the CSs are "independent" --> dis-favours individual dominant proportions

    if "masked_mae" in eval_metrics_per_seq.keys():
        # masked MAE - leaving out charge states where both vectors are 0 - based on discussion w/ MW, OS, WG
        eval_metrics_per_seq["masked_mae"].append(
            masked_mean_absolute_error(predicted_label, actual_label)
        )

    if "masked_mse" in eval_metrics_per_seq.keys():
        # masked MSE - leaving out charge states where both vectors are 0 - based on discussion w/ MW, OS, WG
        eval_metrics_per_seq["masked_mse"].append(
            masked_mean_squared_error(predicted_label, actual_label)
        )

    if "upscaled_mse" in eval_metrics_per_seq.keys():
        eval_metrics_per_seq["upscaled_mse"].append(
            upscaled_mean_squared_error(predicted_label, actual_label)
        )

    if "upscaled_mae" in eval_metrics_per_seq.keys():
        eval_metrics_per_seq["upscaled_mae"].append(
            upscaled_mean_absolute_error(predicted_label, actual_label)
        )

    if "pcc" in eval_metrics_per_seq.keys():
        # needs to know the # of elements (size of batch)
        pcc = PearsonCorrCoef(num_outputs=predicted_label.shape[0]).to(device)
        eval_metrics_per_seq["pcc"].append(
            pcc(
                predicted_label.float().T, actual_label.float().T
            )  # transpose cause want pcc per sequence
        )

    if "kl_div" in eval_metrics_per_seq.keys():
        # both need to be probability distr.; calc. mean across CSs per seq.
        eval_metrics_per_seq["kl_div"].append(
            torch.mean(
                F.kl_div(
                    F.log_softmax(
                        predicted_label, dim=1
                    ),  # input needs to be in log-probabilities
                    actual_label.float(),  # if target is not log, log_target param needs to be False (default)
                    reduction="none",
                ),
                dim=1,
            )
        )

    if "js_div" in eval_metrics_per_seq.keys():
        js_div = JensenShannonDivergence(reduction="none").to(device)
        eval_metrics_per_seq["js_div"].append(js_div(predicted_label, actual_label))

    if "spectral_angle" in eval_metrics_per_seq.keys():
        eval_metrics_per_seq["spectral_angle"].append(
            spectral_angle(actual_label, predicted_label)
        )

    if "masked_spectral_angle" in eval_metrics_per_seq.keys():
        eval_metrics_per_seq["masked_spectral_angle"].append(
            masked_spectral_angle(actual_label, predicted_label)
        )

    # TODO add Hinge loss w/ multiclass_mode='one-vs-all'

    # TODO add more evaluation metrics
    # e.g. Hamming distance for observed CSD case

    # TODO add more evaluation metrics

    return eval_metrics_per_seq


def apply_eval_metrics_batchwise(
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    eval_metrics_per_batch: dict,
    device: torch.device,
) -> dict:
    """apply evaluation metrics to predicted and actual labels. Per metric, returns 1 (mean) value across whole batch

    This method is called once per batch. Each time, the eval metric outputs (mean per batch) are successively added
    to the corresponding entry in the dict eval_metrics_per_batch.
    These summed mean metrics per batch will later be divided by the of batches.

    Args:
        predicted_label (torch.Tensor): predicted labels
        actual_label (torch.Tensor): actual labels
        eval_metrics_per_batch (dict): dictionary to store evaluation metrics
        device (torch.device): device where the tensors are
    Returns:
        dict (eval_metrics_per_batch): dictionary with summed-up batch-wise mean per evaluation metric

    Author: Ayla Schröder
    """
    # create copy of eval_metrics_per_batch dict, but empty, to not mix per batch & per seq. values
    eval_metrics_per_batch_local = {}
    for k, v in eval_metrics_per_batch.items():
        eval_metrics_per_batch_local[k] = []

    # feed predicted_label, actual_label and eval_metrics_per_batch_local to sequence-wise method
    eval_metrics_per_batch_local = apply_eval_metrics_per_seq(
        predicted_label=predicted_label,
        actual_label=actual_label,
        eval_metrics_per_seq=eval_metrics_per_batch_local,
        device=device,
    )

    # form mean per metric
    for k, v in eval_metrics_per_batch_local.items():
        if k == "val_loss" or k == "train_loss":
            continue
        else:
            # join the lists of tensors to a numpy array, then calc. mean across seq.
            eval_metrics_per_batch[k] += torch.cat(v).mean().item()

    return eval_metrics_per_batch


def global_multilabel_classification_eval_metrices(
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    global_eval_metrics: dict,
    classification_threshold: float = 0.5,
) -> dict:
    """global confusion matrix scores | multilabel classification - to be used for CSD prediction

    This method is called once per dataset. For each score, a single metric value per class (here CS) is returned.
    Except for MCC, which returns a single value across the CSs.

    Args:
        predicted_label (torch.Tensor): whole dataset of predicted labels, shape: (batchsize, label vector size).
        actual_label (torch.Tensor): whole dataset of actual labels, shape: (batchsize, label vector size).
        global_eval_metrics (dict): dict where metric values are added to per key.
        classification_threshold (float, optional): Threshold used to split gradual values into 2 categories of true & false labels. Defaults to 0.5.

    Returns:
        dict (global_eval_metrics): dictionary, per score 1 vector of single metric value per class (here CS)

    Author:
        Ayla Schröder
    """

    # convert to binary tensors
    pred_label_category = (predicted_label > classification_threshold).int()
    actual_label_category = (actual_label > classification_threshold).int()
    num_classes = predicted_label.shape[1]

    # if "confusion_matrix" in global_eval_metrics.keys():
    #     conf_matrix = MultilabelConfusionMatrix(num_labels=num_classes)
    #     global_eval_metrics["confusion_matrix"] += conf_matrix(
    #         pred_label_category, actual_label_category
    #     )
    #     conf_matrix.plot() # needs to happen outside

    if "accuracy" in global_eval_metrics.keys():
        accuracy = MultilabelAccuracy(num_labels=num_classes, average=None)
        global_eval_metrics["accuracy"] += accuracy(
            pred_label_category, actual_label_category
        )

    if "precision" in global_eval_metrics.keys():
        precision = MultilabelPrecision(num_labels=num_classes, average=None)
        global_eval_metrics["precision"] += precision(
            pred_label_category, actual_label_category
        )

    if "recall" in global_eval_metrics.keys():
        recall = MultilabelRecall(num_labels=num_classes, average=None)
        global_eval_metrics["recall"] += recall(
            pred_label_category, actual_label_category
        )

    if "specificity" in global_eval_metrics.keys():
        specificity = MultilabelSpecificity(num_labels=num_classes, average=None)
        global_eval_metrics["specificity"] += specificity(
            pred_label_category, actual_label_category
        )

    if "f1" in global_eval_metrics.keys():
        f1 = MultilabelF1Score(num_labels=num_classes, average=None)
        global_eval_metrics["f1"] += f1(pred_label_category, actual_label_category)

    if "mcc" in global_eval_metrics.keys():
        # ballanced, binary classification
        mcc = MultilabelMatthewsCorrCoef(num_labels=num_classes)

        global_eval_metrics["mcc_agg"] += mcc(
            pred_label_category, actual_label_category
        )
        # in addition calc. mcc per CS, collect in one tensor
        cs_wise_mcc = torch.empty(num_classes)
        for cs in range(num_classes):
            b_mcc = BinaryMatthewsCorrCoef()
            cs_wise_mcc[cs] = b_mcc(
                pred_label_category[:, cs], actual_label_category[:, cs]
            )

        global_eval_metrics["mcc"] = cs_wise_mcc

    return global_eval_metrics


def global_multiclass_classification_eval_metrices(
    outpath: Path,
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    global_eval_metrics: dict,
    nr_of_charge_states=6,
) -> dict:
    """global confusion matrix scores for Multiclass classification - to be used for dominant CS prediction"""

    if "confusion_matrix" in global_eval_metrics.keys():
        confusion_matrix = MulticlassConfusionMatrix(num_classes=nr_of_charge_states)
        global_eval_metrics["confusion_matrix"] = confusion_matrix(
            predicted_label, actual_label
        )
        # confusion_matrix.plot()
        # save_fig(outpath)
        # plt.close()

    if "accuracy" in global_eval_metrics.keys():
        accuracy = MulticlassAccuracy(num_classes=nr_of_charge_states)
        global_eval_metrics["accuracy"] += accuracy(predicted_label, actual_label)

    if "precision" in global_eval_metrics.keys():
        precision = MulticlassPrecision(num_classes=nr_of_charge_states)
        global_eval_metrics["precision"] += precision(predicted_label, actual_label)

    if "recall" in global_eval_metrics.keys():
        recall = MulticlassRecall(num_classes=nr_of_charge_states)
        global_eval_metrics["recall"] += recall(predicted_label, actual_label)

    if "specificity" in global_eval_metrics.keys():
        specificity = MulticlassSpecificity(num_classes=nr_of_charge_states)
        global_eval_metrics["specificity"] += specificity(predicted_label, actual_label)

    if "f1" in global_eval_metrics.keys():
        f1 = MulticlassF1Score(num_classes=nr_of_charge_states)
        global_eval_metrics["f1"] += f1(predicted_label, actual_label)

    if "mcc" in global_eval_metrics.keys():
        mcc = MulticlassMatthewsCorrCoef(num_classes=nr_of_charge_states)
        global_eval_metrics["mcc"] = mcc(predicted_label, actual_label)

    return global_eval_metrics
