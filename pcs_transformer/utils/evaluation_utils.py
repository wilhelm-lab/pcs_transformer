"""method to apply Pytorch evaluation metrics & definition of custom metrics (untill they are moved to dlomix)

Author: Ayla Schröder
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
    MulticlassMatthewsCorrCoef,
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassSpecificity,
)

from .custom_losses import (
    AdjustedMAELoss,
    AdjustedMSELoss,
    CosineLoss,
    CRPSLoss,
    EuclideanDistanceLoss,
    JSDivergenceLoss,
    RootCosineDistance,
    WassersteinLoss,
)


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
        self.euclid_dist = EuclideanDistanceLoss(reduction=reduction, normalization=normalization)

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


LOGIT_ONLY_METRICS = ("soft_ce", "cross_entropy", "kl_div")

DEFAULT_SEQ_METRICS = [
    "euclid_dist",
    "mse",
    "mae",
    "cosine_dist",
    "root_cosine_dist",
    "wasserstein",
    "js_div",
    "pcc",
]


def apply_eval_metrics_per_seq(
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    eval_metrics_per_seq: dict,
    device: torch.device,
) -> dict:
    """apply evaluation metrics to predicted and actual labels. Per metric,
    returns 1 value per sequence/entry of the input tensors

    This method can be called once per batch or on a whole dataset.

    IMPORTANT: predicted_label AND actual_label must both already be in probability space (each row
    is a probability vector, e.g. the entmax15-normalized model output). NO normalization is applied
    here, so passing logits gives wrong metric values.

    Args:
        predicted_label (torch.Tensor): predicted labels, probability vectors
        actual_label (torch.Tensor): actual labels, probability vectors
        eval_metrics_per_seq (dict): dictionary to store evaluation metrics; the keys define which
            metrics are computed. The metrics "soft_ce", "cross_entropy" and "kl_div" are not
            supported (they require logits) and raise a ValueError.
        device (torch.device): device where the tensors are
    Returns:
        dict (eval_metrics_per_seq): dictionary with sequence-wise values per evaluation metric

    Author: Ayla Schröder
    """
    unsupported = [m for m in LOGIT_ONLY_METRICS if m in eval_metrics_per_seq.keys()]
    if unsupported:
        raise ValueError(
            f"""The metrics {unsupported} require logits, but apply_eval_metrics_per_seq expects probability vectors
            - not supported."""
        )

    # for now, reusing custom loss functions as evaluation metrics --> will reduce to meaningful set later
    # TODO clean this up, also via dict - need to handle diff. params required for certain metrics

    if "euclid_dist" in eval_metrics_per_seq.keys():
        ed = EuclideanDistanceLoss(reduction="none", normalization=None).to(device)
        eval_metrics_per_seq["euclid_dist"].append(ed(predicted_label, actual_label))
    if "euclid_sim" in eval_metrics_per_seq.keys():
        es = EuclideanSimilarity(reduction="none", normalization=None).to(device)
        eval_metrics_per_seq["euclid_sim"].append(es(predicted_label, actual_label))
    if "mse" in eval_metrics_per_seq.keys():
        mse = AdjustedMSELoss(reduction="none", normalization=None).to(device)
        eval_metrics_per_seq["mse"].append(mse(predicted_label, actual_label))
    if "masked_mse" in eval_metrics_per_seq.keys():
        # masked MSE - leaving out charge states where both vectors are 0 - based on discussion w/ MW, OS, WG
        mmse = AdjustedMSELoss(reduction="none", normalization=None, masking=True).to(device)
        eval_metrics_per_seq["masked_mse"].append(mmse(predicted_label, actual_label))
    if "mae" in eval_metrics_per_seq.keys():
        mae = AdjustedMAELoss(reduction="none", normalization=None).to(device)
        eval_metrics_per_seq["mae"].append(mae(predicted_label, actual_label))
    if "masked_mae" in eval_metrics_per_seq.keys():
        # masked MAE - leaving out charge states where both vectors are 0 - based on discussion w/ MW, OS, WG
        mmae = AdjustedMAELoss(reduction="none", normalization=None, masking=True).to(device)
        eval_metrics_per_seq["masked_mae"].append(mmae(predicted_label, actual_label))
    if "cosine_dist" in eval_metrics_per_seq.keys():
        cos = CosineLoss(reduction="none").to(device)
        eval_metrics_per_seq["cosine_dist"].append(cos(predicted_label, actual_label))
    if "root_cosine_dist" in eval_metrics_per_seq.keys():
        rcs = RootCosineDistance(reduction="none", normalization=None).to(device)
        eval_metrics_per_seq["root_cosine_dist"].append(rcs(predicted_label, actual_label))
    if "wasserstein" in eval_metrics_per_seq.keys():
        ws = WassersteinLoss(reduction="none", normalization=None).to(device)
        eval_metrics_per_seq["wasserstein"].append(ws(predicted_label, actual_label))
    if "js_div" in eval_metrics_per_seq.keys():
        js = JSDivergenceLoss(reduction="none", normalization=None).to(device)
        eval_metrics_per_seq["js_div"].append(js(predicted_label, actual_label))
    if "crps" in eval_metrics_per_seq.keys():
        crps = CRPSLoss(reduction="none", normalization=None).to(device)
        eval_metrics_per_seq["crps"].append(crps(predicted_label, actual_label))

    if "pcc" in eval_metrics_per_seq.keys():
        eval_metrics_per_seq["pcc"].append(pcc_per_sequence(predicted_label, actual_label))
    if "spectral_angle" in eval_metrics_per_seq.keys():
        eval_metrics_per_seq["spectral_angle"].append(spectral_angle(actual_label, predicted_label))

    return eval_metrics_per_seq


def apply_eval_metrics_mean_across_seq(
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    eval_metrics_mean_across_seq: dict,
    device: torch.device,
) -> dict:
    """apply evaluation metrics to predicted and actual labels. Per metric, returns 1 (mean) value across whole batch.

    IMPORTANT: predicted_label AND actual_label must both already be in probability space (each row
    is a probability vector, e.g. the entmax15-normalized model output). NO normalization is applied
    here, so passing logits gives wrong metric values.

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


def global_multiclass_classification_eval_metrices(
    outpath: Path,
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    global_eval_metrics: dict,
    nr_of_charge_states=6,
) -> dict:
    """global confusion matrix scores for Multiclass classification - to be used for dominant CS prediction

    This method is called once per dataset. For each score, a single metric value per class (here CS) is returned.
    Except for MCC, which returns a single value across the CSs.

    Args:
        outpath (Path): path where to save confusion matrix plot
        predicted_label (torch.Tensor): whole dataset of predicted labels, shape: (batchsize, single dom. CS).
        actual_label (torch.Tensor): whole dataset of actual labels, shape: (batchsize, single dom. CS).
        global_eval_metrics (dict): dict where metric values are added to per key.
        nr_of_charge_states (int, optional): number of classes. Defaults to 6.
    Returns:
        dict (global_eval_metrics): dictionary, per score 1 vector of single metric value per class (here CS)

    Author:
        Ayla Schröder
    """

    if "confusion_matrix" in global_eval_metrics.keys():
        confusion_matrix = MulticlassConfusionMatrix(num_classes=nr_of_charge_states)
        global_eval_metrics["confusion_matrix"] = confusion_matrix(predicted_label, actual_label)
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


def evaluate_predictions_per_group(
    per_seq_df: pd.DataFrame,
    outdir: Path,
    num_charges: int,
    group_cols: tuple | list = ("PXD_id", "raw_file_int_categ"),
    seq_metric_list: list = DEFAULT_SEQ_METRICS,
    chunk_size: int = 100_000,
    tag: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the per-sequence predictions of inference_utils.run_inference(), per group.

    Args:
        per_seq_df (pd.DataFrame): output of run_inference(): one row per sequence across all groups,
            with loss, dominant_cs, predicted_dom_cs, the group columns and, for CSD models,
            csd_vector & csd_prediction (both in probability space).
        config (dict): parsed model config; used for the number of charge states.
        outdir (Path): directory the two result tables are saved to.
        group_cols (tuple | list, optional): columns defining one group. Defaults to
            ("PXD_id", "raw_file_int_categ").
        seq_metric_list (list, optional): sequence-wise CSD metrics to compute (keys of
            apply_eval_metrics_per_seq); only used if the table has csd_vector & csd_prediction.
            Defaults to DEFAULT_SEQ_METRICS.
        chunk_size (int, optional): number of sequences per metric computation batch.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (per_seq_metrics_df, per_group_metrics_df).
            * per_seq_metrics_df: 1 row per sequence (same row order as per_seq_df): group columns,
              modified_sequence, dominant_cs, predicted_dom_cs, dom_cs_error, loss and for CSD
              number_diff_cs plus one column per metric.
            * per_group_metrics_df: 1 row per group: group columns, n, mean/median/std of loss,
              dom_cs_error and each metric, and the MCC of the dominant CS.
        Saved as eval_metrics_per_sequence.parquet & eval_metrics_per_group.parquet in outdir.

    Author: Ayla Schröder
    """
    group_cols = list(group_cols)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    per_seq = per_seq_df[
        group_cols
        + [
            c
            for c in [
                "modified_sequence",
                "proforma",
                "dominant_cs",
                "predicted_dom_cs",
                "loss",
                "csd_vector",
                "csd_prediction",
            ]
            if (c not in group_cols and c in per_seq_df)
        ]
    ].copy()

    if "predicted_dom_cs" in per_seq.columns:
        per_seq["dom_cs_error"] = per_seq["predicted_dom_cs"] - per_seq["dominant_cs"]

    value_cols = ["loss", "dom_cs_error"]

    if "csd_prediction" in per_seq_df.columns and "csd_vector" in per_seq_df.columns:
        metrics = list(seq_metric_list)
        pred_all = np.stack(per_seq_df["csd_prediction"].to_numpy())
        label_all = np.stack(per_seq_df["csd_vector"].to_numpy())
        collected = {m: [] for m in metrics}
        for start in range(0, len(per_seq_df), chunk_size):
            chunk = {m: [] for m in metrics}
            chunk = apply_eval_metrics_per_seq(
                predicted_label=torch.tensor(pred_all[start : start + chunk_size], dtype=torch.float32),
                actual_label=torch.tensor(label_all[start : start + chunk_size], dtype=torch.float32),
                eval_metrics_per_seq=chunk,
                device="cpu",
            )
            for m in metrics:
                collected[m].append(torch.cat(chunk[m]).numpy())
        for m in metrics:
            per_seq[m] = np.concatenate(collected[m])
        per_seq["number_diff_cs"] = (label_all != 0).sum(axis=1)
        value_cols += metrics

    per_seq.to_parquet(outdir / f"eval_metrics_per_sequence{tag}.parquet", index=False)

    if "predicted_dom_cs" in per_seq.columns:
        # per group: mean, median & std of the sequence-wise values, and the global dominant CS MCC
        agg = per_seq.groupby(group_cols)[value_cols].agg(["mean", "median", "std"])
        agg.columns = [f"{stat}_{col}" for col, stat in agg.columns]
        per_group = agg.reset_index()
        per_group.insert(len(group_cols), "n", per_seq.groupby(group_cols).size().values)

        mcc_per_group = []
        for _, sdf in per_seq.groupby(group_cols):
            mcc_res = global_multiclass_classification_eval_metrices(
                outpath=None,
                predicted_label=torch.tensor(sdf["predicted_dom_cs"].values) - 1,
                actual_label=torch.tensor(sdf["dominant_cs"].values) - 1,
                global_eval_metrics={"mcc": 0.0},
                nr_of_charge_states=num_charges,
            )
            mcc_per_group.append(mcc_res["mcc"].item())
        per_group["mcc"] = mcc_per_group

        per_group.to_parquet(outdir / f"eval_metrics_per_group{tag}.parquet", index=False)

    else:
        per_group = None

    return per_seq, per_group
