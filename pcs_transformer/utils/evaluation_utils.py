"""method to apply Pytorch evaluation metrics & definition of custom metrics (untill they are moved to dlomix)

Author: Ayla Schröder
"""
from pathlib import Path
import matplotlib.pyplot as plt

import numpy as np
import torch
import torch.nn as nn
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

from .custom_losses import (
    AdjustedKLDivLoss,
    AdjustedMAELoss,
    AdjustedMSELoss,
    CosineLoss,
    CRPSLoss,
    EuclideanDistanceLoss,
    JSDivergenceLoss,
    RootCosineDistance,
    SoftCrossEntropyLoss,
    WassersteinLoss,
)

from codebase.plotting.plotting_utils import save_fig


class EuclideanSimilarity(nn.Module):
    """Euclidean similarity metric.
    Similarity derived from Euclidean distance.
    1 means identical, 0 means maximally different (distance = sqrt(2))

    Args:
        reduction (str): reduction method to apply, must be in ['none', 'mean',
            'sum']. 'none' returns per sequence output.

    Author:
        Ayla Schröder
    """

    def __init__(self, reduction, normalization):
        super().__init__()
        self.reduction = reduction
        self.euclid_dist = EuclideanDistanceLoss(
            reduction=reduction, normalization=normalization
        )

    def forward(self, y_pred, y_true):
        euclid_distance = self.euclid_dist(y_pred, y_true)
        euclid_similarity = 1 - euclid_distance / np.sqrt(2)
        return euclid_similarity


def pcc_per_sequence(y_true, y_pred, eps=1e-8):
    """Pearson correlation coefficient per sequence.

    Args:
        y_true (torch.Tensor): true labels
        y_pred (torch.Tensor): predicted labels
        eps (float, optional): small value to avoid division by zero. Defaults to 1e-8.

    Returns:
        torch.Tensor: Pearson correlation coefficient per sequence

    """
    y_true_centered = y_true - torch.mean(y_true, dim=-1, keepdim=True)
    y_pred_centered = y_pred - torch.mean(y_pred, dim=-1, keepdim=True)

    covariance = torch.sum(y_true_centered * y_pred_centered, dim=-1)
    y_true_std = torch.sqrt(torch.sum(y_true_centered**2, dim=-1))
    y_pred_std = torch.sqrt(torch.sum(y_pred_centered**2, dim=-1))

    pcc = covariance / (y_true_std * y_pred_std + eps)
    return pcc


def spectral_distance(y_true, y_pred, eps=1e-8):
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

    # L2-normalized vectors
    pred_norm = F.normalize(y_pred, p=2, dim=-1, eps=eps)
    true_norm = F.normalize(y_true, p=2, dim=-1, eps=eps)

    # Dot product
    product = torch.sum(pred_norm * true_norm, dim=1)

    # Clip to valid arccos range
    product = torch.clamp(product, -1.0 + eps, 1.0 - eps)

    # Spectral angle
    arccos = torch.acos(product)

    # Return normalized distance
    return 2 * arccos / np.pi


def spectral_angle(y_true, y_pred):
    """Spectral angle metric.
    1 means identical, 0 means maximally different

    Args:
        y_true (torch.Tensor): true labels
        y_pred (torch.Tensor): predicted labels
    Returns:
        torch.Tensor: spectral angle similarity

    Author:
        Ayla Schröder
    """
    return 1 - spectral_distance(y_true, y_pred)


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
    # for now, reusing custom loss functions as evaluation metrics --> will reduce to meaningful set later
    # TODO clean this up, also via dict - need to handle diff. params required for certain metrics

    if "euclid_dist" in eval_metrics_per_seq.keys():
        ed = EuclideanDistanceLoss(reduction="none", normalization="entmax").to(device)
        eval_metrics_per_seq["euclid_dist"].append(ed(predicted_label, actual_label))
    if "euclid_sim" in eval_metrics_per_seq.keys():
        es = EuclideanSimilarity(reduction="none", normalization="entmax").to(device)
        eval_metrics_per_seq["euclid_sim"].append(es(predicted_label, actual_label))
    if "mse" in eval_metrics_per_seq.keys():
        mse = AdjustedMSELoss(reduction="none", normalization="entmax").to(device)
        eval_metrics_per_seq["mse"].append(mse(predicted_label, actual_label))
    if "masked_mse" in eval_metrics_per_seq.keys():
        # masked MSE - leaving out charge states where both vectors are 0 - based on discussion w/ MW, OS, WG
        mmse = AdjustedMSELoss(
            reduction="none", normalization="entmax", masking=True
        ).to(device)
        eval_metrics_per_seq["masked_mse"].append(mmse(predicted_label, actual_label))
    if "mae" in eval_metrics_per_seq.keys():
        mae = AdjustedMAELoss(reduction="none", normalization="entmax").to(device)
        eval_metrics_per_seq["mae"].append(mae(predicted_label, actual_label))
    if "masked_mae" in eval_metrics_per_seq.keys():
        # masked MAE - leaving out charge states where both vectors are 0 - based on discussion w/ MW, OS, WG
        mmae = AdjustedMAELoss(
            reduction="none", normalization="entmax", masking=True
        ).to(device)
        eval_metrics_per_seq["masked_mae"].append(mmae(predicted_label, actual_label))
    if "soft_ce" in eval_metrics_per_seq.keys():
        soft_ce = SoftCrossEntropyLoss(reduction="none").to(device)
        eval_metrics_per_seq["soft_ce"].append(soft_ce(predicted_label, actual_label))
    if "cross_entropy" in eval_metrics_per_seq.keys():
        # reduction "none" returns 1 value per sequence
        # CrossEntropyLoss expects only the index of the dominant class for the label, the prediction is the raw logits
        class_indices = torch.argmax(actual_label, dim=1)
        eval_metrics_per_seq["cross_entropy"].append(
            F.cross_entropy(predicted_label, class_indices, reduction="none")
        )
        # TODO consider using nn.CrossEntropyLoss(reduction="none"),  # not now, cause not needed for CSD vectors
    if "kl_div" in eval_metrics_per_seq.keys():
        kl = AdjustedKLDivLoss(reduction="none").to(device)
        eval_metrics_per_seq["kl_div"].append(kl(predicted_label, actual_label))
    if "cosine_dist" in eval_metrics_per_seq.keys():
        cos = CosineLoss(reduction="none").to(device)
        eval_metrics_per_seq["cosine_dist"].append(cos(predicted_label, actual_label))
    if "root_cosine_dist" in eval_metrics_per_seq.keys():
        rcs = RootCosineDistance(reduction="none", normalization="entmax").to(device)
        eval_metrics_per_seq["root_cosine_dist"].append(
            rcs(predicted_label, actual_label)
        )
    if "wasserstein" in eval_metrics_per_seq.keys():
        ws = WassersteinLoss(reduction="none", normalization="entmax").to(device)
        eval_metrics_per_seq["wasserstein"].append(ws(predicted_label, actual_label))
    if "js_div" in eval_metrics_per_seq.keys():
        js = JSDivergenceLoss(reduction="none", normalization="entmax").to(device)
        eval_metrics_per_seq["js_div"].append(js(predicted_label, actual_label))
    if "crps" in eval_metrics_per_seq.keys():
        crps = CRPSLoss(reduction="none", normalization="entmax").to(device)
        eval_metrics_per_seq["crps"].append(crps(predicted_label, actual_label))

    if "pcc" in eval_metrics_per_seq.keys():
        eval_metrics_per_seq["pcc"].append(
            pcc_per_sequence(predicted_label, actual_label)
        )
    if "spectral_angle" in eval_metrics_per_seq.keys():
        eval_metrics_per_seq["spectral_angle"].append(
            spectral_angle(actual_label, predicted_label)
        )

    # TODO add more evaluation metrics

    return eval_metrics_per_seq


def apply_eval_metrics_mean_across_seq(
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    eval_metrics_mean_across_seq: dict,
    device: torch.device,
) -> dict:
    """apply evaluation metrics to predicted and actual labels. Per metric, returns 1 (mean) value across whole batch

    This method is called once per batch. Each time, the eval metric outputs (mean per batch) are successively added
    to the corresponding entry in the dict eval_metrics_mean_across_seq.
    These summed mean metrics per batch will later be divided by the of batches.

    Args:
        predicted_label (torch.Tensor): predicted labels
        actual_label (torch.Tensor): actual labels
        eval_metrics_mean_across_seq (dict): dictionary to store evaluation metrics.
            Format: {metric_name: metric_value}, where metric_value is a single value,
            this value is zero in the beginning, to which the mean metric value
            per batch is added in each call of this method.
        device (torch.device): device where the tensors are
    Returns:
        dict (eval_metrics_mean_across_seq): dictionary with summed-up batch-wise mean per evaluation metric

    Author: Ayla Schröder
    """
    # create copy of eval_metrics_mean_across_seq dict, but empty, to not mix per batch & per seq. values
    eval_metrics_mean_across_seq_local = {}
    for k, v in eval_metrics_mean_across_seq.items():
        eval_metrics_mean_across_seq_local[k] = []

    # feed predicted_label, actual_label and eval_metrics_mean_across_seq_local to sequence-wise method
    eval_metrics_mean_across_seq_local = apply_eval_metrics_per_seq(
        predicted_label=predicted_label,
        actual_label=actual_label,
        eval_metrics_per_seq=eval_metrics_mean_across_seq_local,
        device=device,
    )

    # form mean per metric
    for k, v in eval_metrics_mean_across_seq_local.items():
        if k == "val_loss" or k == "train_loss" or len(v) == 0:
            continue
        else:
            # v is a list with a single tensor in it
            eval_metrics_mean_across_seq[k] += v[0].mean().item()

    return eval_metrics_mean_across_seq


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
    device=None,
) -> dict:
    """global confusion matrix scores for Multiclass classification - to be used for dominant CS prediction

    This method is called once per dataset. For each score, a single metric value per class (here CS) is returned.
    Except for MCC, which returns a single value across the CSs.

    Args:
        outpath (Path): path where to save confusion matrix plot
        predicted_label (torch.Tensor): whole dataset of predicted labels, shape: (batchsize, label vector size).
        actual_label (torch.Tensor): whole dataset of actual labels, shape: (batchsize, label vector size).
        global_eval_metrics (dict): dict where metric values are added to per key.
        nr_of_charge_states (int, optional): number of classes. Defaults to 6.
    Returns:
        dict (global_eval_metrics): dictionary, per score 1 vector of single metric value per class (here CS)

    Author:
        Ayla Schröder
    """
    # rescale labels from 1 to nr_of_charge_states to 0 to (nr_of_charge_states - 1) because
    # MCC calculation always starts at 0
    predicted_label = predicted_label - 1.0
    actual_label = actual_label - 1.0

    if "confusion_matrix" in global_eval_metrics.keys():
        confusion_matrix = MulticlassConfusionMatrix(num_classes=nr_of_charge_states).to(device=device)
        global_eval_metrics["confusion_matrix"] = confusion_matrix(
            predicted_label, actual_label
        )
        confusion_matrix.plot()
        save_fig(outpath)
        plt.close()

    if "accuracy" in global_eval_metrics.keys():
        accuracy = MulticlassAccuracy(num_classes=nr_of_charge_states).to(device=device)
        global_eval_metrics["accuracy"] += accuracy(predicted_label, actual_label)

    if "precision" in global_eval_metrics.keys():
        precision = MulticlassPrecision(num_classes=nr_of_charge_states).to(device=device)
        global_eval_metrics["precision"] += precision(predicted_label, actual_label)

    if "recall" in global_eval_metrics.keys():
        recall = MulticlassRecall(num_classes=nr_of_charge_states).to(device=device)
        global_eval_metrics["recall"] += recall(predicted_label, actual_label)

    if "specificity" in global_eval_metrics.keys():
        specificity = MulticlassSpecificity(num_classes=nr_of_charge_states).to(device=device)
        global_eval_metrics["specificity"] += specificity(predicted_label, actual_label)

    if "f1" in global_eval_metrics.keys():
        f1 = MulticlassF1Score(num_classes=nr_of_charge_states).to(device=device)
        global_eval_metrics["f1"] += f1(predicted_label, actual_label)

    if "mcc" in global_eval_metrics.keys():
        mcc = MulticlassMatthewsCorrCoef(num_classes=nr_of_charge_states).to(device=device)
        global_eval_metrics["mcc"] = mcc(predicted_label, actual_label)

    return global_eval_metrics
