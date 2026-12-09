"""Evaluation metrics: sequence-wise CSD metrics, dominant CS classification metrics (MCC) & the evaluation of
inference results per group

All sequence-wise CSD metrics expect the predictions AND the labels to already be in probability space (each row a
probability vector over the CSs, index 0 = CS 1). No normalization of any kind is applied here, e.g. the outputs of
sota models w/ a softmax output layer are evaluated as they are. The metrics are pure tensor functions, independent
of the loss functions in custom_losses.py (those normalize & clamp their inputs).

Single- & multi-CS sequences are defined by the label: number of CSs w/ a non-zero label value (number_diff_cs).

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

# minimum predicted value for a CS to count as predicted; only used by the metrics that can't work w/o a threshold
# (THRESHOLD_METRICS), the labels are never thresholded
DEFAULT_CS_PRESENCE_THRESHOLD = 0.001


def _cdf(v: torch.Tensor) -> torch.Tensor:
    """cumulative distribution over the CSs"""
    return torch.cumsum(v, dim=-1)


def _charges(v: torch.Tensor) -> torch.Tensor:
    """CS values 1..n matching the last dimension of v"""
    return torch.arange(1, v.shape[-1] + 1, dtype=v.dtype, device=v.device)


def hellinger_distance(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Hellinger distance H = sqrt(1 - BC) per sequence, w/ the Bhattacharyya coefficient BC = sum sqrt(pred * label),
    range [0, 1]. Order of the CSs not considered; sensitive to missing / additional CSs (the square root boosts small
    values). H^2 = 1 - BC is what custom_losses.RootCosineDistance computes.

    Author: Ayla Schröder
    """
    bc = torch.sum(torch.sqrt(pred * label), dim=-1)
    # float rounding can give BC slightly > 1
    return torch.sqrt(torch.clamp(1.0 - bc, min=0.0))


def wasserstein_1(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """1-Wasserstein distance (earth mover's distance) per sequence, in units of CSs: sum_k |F_pred(k) - F_label(k)|,
    range [0, n_CS - 1]. Considers the order of the CSs, deviations by several CSs cost more (linearly).

    Author: Ayla Schröder
    """
    return torch.sum(torch.abs(_cdf(pred) - _cdf(label)), dim=-1)


def ranked_probability_score(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Ranked probability score (RPS), unnormalized, per sequence: sum_k (F_pred(k) - F_label(k))^2, range
    [0, n_CS - 1]. Considers the order of the CSs; same as W1 for a shift of the whole mass, more lenient on spread
    mass. For a distributional label: squared Cramer distance (see custom_losses.RPSLoss).

    Author: Ayla Schröder
    """
    return torch.sum((_cdf(pred) - _cdf(label)) ** 2, dim=-1)


def mean_charge(v: torch.Tensor) -> torch.Tensor:
    """expected CS sum_z v_z * z per sequence (v: probability vector, index 0 = CS 1)"""
    return torch.sum(v * _charges(v), dim=-1)


def charge_spread(v: torch.Tensor) -> torch.Tensor:
    """standard deviation of the CS sqrt(sum_z v_z * (z - mean_charge)^2) per sequence"""
    mu = mean_charge(v).unsqueeze(-1)
    return torch.sqrt(torch.clamp(torch.sum(v * (_charges(v) - mu) ** 2, dim=-1), min=0.0))


def delta_mean_charge(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Signed mean-charge difference E_pred[z] - E_label[z] per sequence, in CSs. > 0: CSD predicted too high.
    |delta| <= W1, equality iff the CDFs don't cross.

    Author: Ayla Schröder
    """
    return mean_charge(pred) - mean_charge(label)


def delta_charge_spread(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Signed difference of the CS standard deviations sd_pred - sd_label per sequence, in CSs. > 0: CSD predicted
    too broad, < 0: too peaked.

    Author: Ayla Schröder
    """
    return charge_spread(pred) - charge_spread(label)


def exact_set_match(pred: torch.Tensor, label: torch.Tensor, threshold: float) -> torch.Tensor:
    """1.0 if the set of predicted CSs (pred >= threshold) equals the set of label CSs (label > 0), else 0.0, per
    sequence. The mean is the exact-set-match rate. Labels are not thresholded.

    Author: Ayla Schröder
    """
    return torch.all((pred >= threshold) == (label > 0), dim=-1).to(pred.dtype)


def label_mass_missed(pred: torch.Tensor, label: torch.Tensor, threshold: float) -> torch.Tensor:
    """Label mass on the CSs that are not predicted (pred < threshold) per sequence, range [0, 1]: missing CSs.

    Author: Ayla Schröder
    """
    return torch.sum(label * (pred < threshold), dim=-1)


def mass_outside_label_cs(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Predicted mass on CSs w/o label mass (label == 0) per sequence, range [0, 1]: additional CSs. No threshold,
    i.e. small non-zero predicted values (e.g. softmax tails) count as they are.

    Author: Ayla Schröder
    """
    return torch.sum(pred * (label == 0), dim=-1)


def _ratio_on_label_cs(pred: torch.Tensor, label: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """prediction renormalized to the label CSs (label > 0) & a mask of the sequences the ratio metrics are defined for:
    multi-CS label (>= 2 CSs) and >= 2 non-zero predicted values on the label CSs"""
    on_label = label > 0
    pred_on_label = pred * on_label
    valid = (on_label.sum(dim=-1) >= 2) & (((pred > 0) & on_label).sum(dim=-1) >= 2)
    mass = pred_on_label.sum(dim=-1, keepdim=True)
    pred_renorm = pred_on_label / torch.where(mass > 0, mass, torch.ones_like(mass))
    return pred_renorm, valid


def ratio_tv(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Ratio TV per sequence: total variation distance between the label & the prediction renormalized to the label
    CSs, range [0, 1]. Only the ratios between the label CSs count, not the mass on other CSs.
    NaN for single-CS labels & if < 2 predicted values on the label CSs are non-zero (ratio not defined).

    Author: Ayla Schröder
    """
    pred_renorm, valid = _ratio_on_label_cs(pred, label)
    tv = 0.5 * torch.sum(torch.abs(pred_renorm - label), dim=-1)
    return torch.where(valid, tv, torch.full_like(tv, float("nan")))


def signed_ratio_tv(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Signed ratio error per sequence: renormalized prediction (see ratio_tv) minus label at the label's dominant CS,
    range [-1, 1]. > 0: CSD predicted too peaked towards the dominant CS. For 2-CS labels |signed| = ratio TV.
    NaN where ratio_tv is NaN & for labels w/o a unique dominant CS (e.g. 0.5 / 0.5).

    Author: Ayla Schröder
    """
    pred_renorm, valid = _ratio_on_label_cs(pred, label)
    label_max, dom = torch.max(label, dim=-1, keepdim=True)
    unique_dom = (label == label_max).sum(dim=-1) == 1
    signed = (torch.gather(pred_renorm, -1, dom) - label_max).squeeze(-1)
    return torch.where(valid & unique_dom, signed, torch.full_like(signed, float("nan")))


def pcc_per_sequence(y_true, y_pred, eps=1e-8):
    """Pearson correlation coefficient per sequence. (because reported for Guan & CPred models)

    Args:
        y_true (torch.Tensor): true labels
        y_pred (torch.Tensor): predicted labels
        eps (float, optional): small value to avoid division by zero. Defaults to 1e-8.

    Returns:
        torch.Tensor: Pearson correlation coefficient per sequence

    Author:
        Ayla Schröder
    """
    y_true_centered = y_true - torch.mean(y_true, dim=-1, keepdim=True)
    y_pred_centered = y_pred - torch.mean(y_pred, dim=-1, keepdim=True)

    covariance = torch.sum(y_true_centered * y_pred_centered, dim=-1)
    y_true_std = torch.sqrt(torch.sum(y_true_centered**2, dim=-1))
    y_pred_std = torch.sqrt(torch.sum(y_pred_centered**2, dim=-1))

    pcc = covariance / (y_true_std * y_pred_std + eps)
    return pcc


def cosine_similarity(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Cosine similarity per sequence, range [0, 1] for probability vectors (as reported by Gorshkov et al.).

    Author: Ayla Schröder
    """
    return F.cosine_similarity(pred, label, dim=-1)


# the fixed set of sequence-wise CSD evaluation metrics: name -> function(pred, label)
SEQ_METRIC_FUNCTIONS = {
    "wasserstein": wasserstein_1,
    "hellinger": hellinger_distance,
    "delta_mean_cs": delta_mean_charge,
    "delta_cs_spread": delta_charge_spread,
    "exact_set_match": exact_set_match,
    "mass_outside_label_cs": mass_outside_label_cs,
    "label_mass_missed": label_mass_missed,
    "ratio_tv": ratio_tv,
    "signed_ratio_tv": signed_ratio_tv,
    "rps": ranked_probability_score,
    "pcc": lambda pred, label: pcc_per_sequence(label, pred),
    "cosine_sim": cosine_similarity,
}
# metrics that can't work w/o a threshold on the predicted values (additional argument threshold)
THRESHOLD_METRICS = ("exact_set_match", "label_mass_missed")
# metrics only defined for multi-CS labels (NaN for single-CS labels)
MULTI_CS_ONLY_METRICS = ("ratio_tv", "signed_ratio_tv")

DEFAULT_SEQ_METRICS = list(SEQ_METRIC_FUNCTIONS)


def number_diff_cs_of(label: torch.Tensor) -> torch.Tensor:
    """number of CSs w/ a non-zero label value per sequence (1: single-CS, > 1: multi-CS)"""
    return (label > 0).sum(dim=-1)


def _r2_and_pearson(observed: torch.Tensor, predicted: torch.Tensor, tol: float = 1e-9) -> tuple[float, float]:
    """R2 = 1 - SS(observed - predicted) / SS(observed) (observed: deviations w/ mean 0 per peptide, so no centering)
    & the Pearson correlation; NaN if undefined (no rows, no variation). Deviations below tol count as 0 variation, as
    float rounding (~1e-16) of constant predictions would otherwise give a spurious correlation."""
    if observed.numel() == 0:
        return float("nan"), float("nan")
    ss_obs = (observed**2).sum()
    r2 = (1 - ((observed - predicted) ** 2).sum() / ss_obs).item() if ss_obs > 0 else float("nan")
    if observed.abs().max() < tol or predicted.abs().max() < tol:
        return r2, float("nan")
    o, p = observed - observed.mean(), predicted - predicted.mean()
    pearson = ((o * p).sum() / torch.sqrt((o**2).sum() * (p**2).sum())).item()
    return r2, pearson


def within_peptide_agreement(
    pred: torch.Tensor,
    label: torch.Tensor,
    peptide_ids,
    min_obs: int = 2,
) -> dict:
    """Does the model predict the differences between the observations of the SAME peptide (e.g. its raw files, w/ their
    PID / RID) in the right direction & size? Unlike the sequence-wise metrics, which are dominated by the differences
    between peptides.

    Per observation, the deviation of the mean CS (sum_z z * q_z) from the peptide's own average over its observations
    (peptides w/ >= min_obs observations), for label & prediction; then, pooled over all these observations:
        R2       1 - SS(d_label - d_pred) / SS(d_label): share of the within-peptide variation explained; 1 = perfect,
                 0 = no better than predicting the same CSD in all observations (e.g. sequence-only models), < 0 worse
        Pearson  correlation of d_pred & d_label: right direction regardless of the size; NaN if the prediction
                 doesn't vary within peptides (sequence-only models)
    Also only over the observations w/ a single- / multi-CS label (deviations still relative to the average over all
    observations of the peptide).

    IMPORTANT: pred & label must be probability vectors (no normalization applied here).

    Args:
        pred (torch.Tensor): predicted CSDs, shape (N, C)
        label (torch.Tensor): label CSDs, shape (N, C)
        peptide_ids: peptide identity per observation: a 1D tensor / array (e.g. strings or ints) or a 2D tensor of
            encoded sequences (identical rows = same peptide)
        min_obs (int, optional): min. number of observations of a peptide. Defaults to 2.

    Returns:
        dict: within_peptide_r2, within_peptide_pearson, the same w/ suffix _single_cs & _multi_cs, and
            within_peptide_n_peptides & within_peptide_n_obs (peptides w/ >= min_obs observations & their observations)

    Author: Ayla Schröder
    """
    pred = torch.as_tensor(pred).detach().double().cpu()
    label = torch.as_tensor(label).detach().double().cpu()
    if isinstance(peptide_ids, torch.Tensor):
        ids = peptide_ids.detach().cpu()
        _, inverse, counts = torch.unique(
            ids, dim=0 if ids.dim() > 1 else None, return_inverse=True, return_counts=True
        )
    else:  # e.g. strings
        _, inverse, counts = np.unique(np.asarray(peptide_ids), return_inverse=True, return_counts=True)
        inverse, counts = torch.as_tensor(inverse.ravel()), torch.as_tensor(counts)

    def deviation(values: torch.Tensor) -> torch.Tensor:
        """values minus the mean of their peptide"""
        sums = torch.zeros(len(counts), dtype=values.dtype).index_add_(0, inverse, values)
        return values - (sums / counts)[inverse]

    keep = counts[inverse] >= min_obs
    d_pred = deviation(mean_charge(pred))[keep]
    d_label = deviation(mean_charge(label))[keep]
    multi = (number_diff_cs_of(label) > 1)[keep]

    out = {}
    for suffix, rows in (("", slice(None)), ("_single_cs", ~multi), ("_multi_cs", multi)):
        out[f"within_peptide_r2{suffix}"], out[f"within_peptide_pearson{suffix}"] = _r2_and_pearson(
            d_label[rows], d_pred[rows]
        )
    out["within_peptide_n_peptides"] = int((counts >= min_obs).sum())
    out["within_peptide_n_obs"] = int(keep.sum())
    return out


def apply_eval_metrics_per_seq(
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    eval_metrics_per_seq: dict,
    cs_presence_threshold: float = DEFAULT_CS_PRESENCE_THRESHOLD,
) -> dict:
    """apply evaluation metrics to predicted and actual labels. Per metric, returns 1 value per sequence/entry of the
    input tensors

    This method can be called once per batch or on a whole dataset.

    IMPORTANT: predicted_label AND actual_label must both already be in probability space (each row is a probability
    vector, e.g. the entmax15-normalized model output or the softmax output of a sota model). NO normalization is
    applied here, so passing logits gives wrong metric values.

    Args:
        predicted_label (torch.Tensor): predicted labels, probability vectors, shape (n, n_CS)
        actual_label (torch.Tensor): actual labels, probability vectors, same shape
        eval_metrics_per_seq (dict): {metric name: list}; the keys define which metrics are computed (keys of
            SEQ_METRIC_FUNCTIONS), the per-sequence values (1 tensor per call) are appended to the lists.
        cs_presence_threshold (float, optional): minimum predicted value for a CS to count as predicted, only for
            THRESHOLD_METRICS. Defaults to DEFAULT_CS_PRESENCE_THRESHOLD.
    Returns:
        dict (eval_metrics_per_seq): dictionary with sequence-wise values per evaluation metric
    Raises:
        ValueError: for metric names not in SEQ_METRIC_FUNCTIONS

    Author: Ayla Schröder
    """
    unknown = [m for m in eval_metrics_per_seq if m not in SEQ_METRIC_FUNCTIONS]
    if unknown:
        raise ValueError(f"unknown evaluation metrics {unknown}, choose from: {', '.join(SEQ_METRIC_FUNCTIONS)}")

    for metric, values in eval_metrics_per_seq.items():
        fn = SEQ_METRIC_FUNCTIONS[metric]
        if metric in THRESHOLD_METRICS:
            values.append(fn(predicted_label, actual_label, threshold=cs_presence_threshold))
        else:
            values.append(fn(predicted_label, actual_label))

    return eval_metrics_per_seq


CS_CATEGORIES = ("single_cs", "multi_cs")


def apply_eval_metrics_mean_across_seq(
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    eval_metric_sums: dict | None = None,
    metrics: list | tuple = DEFAULT_SEQ_METRICS,
    cs_presence_threshold: float = DEFAULT_CS_PRESENCE_THRESHOLD,
) -> dict:
    """accumulate the sums & counts of the sequence-wise evaluation metrics, separately for single- & multi-CS
    sequences (defined by the label), e.g. across the batches of the validation set. The exact means across all
    sequences are then given by eval_metric_means().

    NaN values (e.g. the ratio metrics for single-CS labels) are not counted.

    IMPORTANT: predicted_label AND actual_label must both already be in probability space, see
    apply_eval_metrics_per_seq().

    Args:
        predicted_label (torch.Tensor): predicted labels, probability vectors
        actual_label (torch.Tensor): actual labels, probability vectors
        eval_metric_sums (dict | None, optional): output of the previous call, None in the first call. Format:
            {f"{metric}_{single_cs|multi_cs}": {"sum": float, "n": int}}
        metrics (list | tuple, optional): metrics to compute (keys of SEQ_METRIC_FUNCTIONS). Defaults to
            DEFAULT_SEQ_METRICS (the fixed set).
        cs_presence_threshold (float, optional): see apply_eval_metrics_per_seq()
    Returns:
        dict (eval_metric_sums): updated sums & counts

    Author: Ayla Schröder
    """
    if eval_metric_sums is None:
        eval_metric_sums = {f"{m}_{cat}": {"sum": 0.0, "n": 0} for m in metrics for cat in CS_CATEGORIES}

    per_seq = apply_eval_metrics_per_seq(
        predicted_label=predicted_label,
        actual_label=actual_label,
        eval_metrics_per_seq={m: [] for m in metrics},
        cs_presence_threshold=cs_presence_threshold,
    )
    multi_cs = number_diff_cs_of(actual_label) > 1

    for metric, values in per_seq.items():
        values = values[0]
        for cat, mask in zip(CS_CATEGORIES, (~multi_cs, multi_cs)):
            selected = values[mask & ~torch.isnan(values)]
            eval_metric_sums[f"{metric}_{cat}"]["sum"] += selected.sum().item()
            eval_metric_sums[f"{metric}_{cat}"]["n"] += selected.numel()

    return eval_metric_sums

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

def eval_metric_means(eval_metric_sums: dict) -> dict:
    """means from the sums & counts of apply_eval_metrics_mean_across_seq(): {f"{metric}_{single_cs|multi_cs}": mean},
    NaN if there was no (non-NaN) value

    Author: Ayla Schröder
    """
    return {k: (v["sum"] / v["n"] if v["n"] > 0 else float("nan")) for k, v in eval_metric_sums.items()}


def global_multiclass_classification_eval_metrices(
    predicted_label: torch.Tensor,
    actual_label: torch.Tensor,
    global_eval_metrics: dict,
    nr_of_charge_states=6,
) -> dict:
    """global confusion matrix scores for Multiclass classification - to be used for dominant CS prediction

    This method is called once per dataset. For each score, a single metric value per class (here CS) is returned.
    Except for MCC, which returns a single value across the CSs.

    Args:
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


def dominant_cs_mcc(predicted_cs, dominant_cs, num_charges: int = 6, one_based: bool = True) -> float:
    """Multiclass MCC of the dominant charge state (see global_multiclass_classification_eval_metrices()).

    Args:
        predicted_cs: predicted dominant CS (array-like, e.g. np.ndarray or torch.Tensor), 1 value per sequence
        dominant_cs: true dominant CS (same shape)
        num_charges (int, optional): number of charge states (classes). Defaults to 6.
        one_based (bool, optional): CS given as 1, 2, ... (True) or as class indices 0, 1, ... (False).
            Defaults to True.

    Returns:
        float: MCC

    Author: Ayla Schröder
    """
    offset = 1 if one_based else 0
    return global_multiclass_classification_eval_metrices(
        predicted_label=torch.as_tensor(np.array(predicted_cs), dtype=torch.long) - offset,
        actual_label=torch.as_tensor(np.array(dominant_cs), dtype=torch.long) - offset,
        global_eval_metrics={"mcc": 0.0},
        nr_of_charge_states=num_charges,
    )["mcc"].item()


def dominant_cs_mcc_of(
    df: pd.DataFrame,
    predicted_column: str = "predicted_dom_cs",
    label_column: str = "dominant_cs",
    num_charges: int = 6,
) -> float:
    """dominant_cs_mcc() of a table w/ 1 row per sequence & the 1-based predicted & true dominant CS, e.g. per group:
    `predictions.groupby("PXD_id").apply(dominant_cs_mcc_of)`

    Author: Ayla Schröder
    """
    return dominant_cs_mcc(df[predicted_column].values, df[label_column].values, num_charges)


def evaluate_predictions_per_group(
    per_seq_df: pd.DataFrame,
    outdir: Path,
    num_charges: int,
    group_cols: tuple | list = ("PXD_id", "raw_file_int_categ"),
    seq_metric_list: list = DEFAULT_SEQ_METRICS,
    cs_presence_threshold: float = DEFAULT_CS_PRESENCE_THRESHOLD,
    split_single_multi_cs: bool = True,
    chunk_size: int = 100_000,
    tag: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the per-sequence predictions of inference_utils.run_inference() (or of a sota model), per group.

    IMPORTANT: csd_vector & csd_prediction must both already be in probability space, NO normalization is applied
    (see apply_eval_metrics_per_seq()).

    Args:
        per_seq_df (pd.DataFrame): output of run_inference(): one row per sequence across all groups,
            with loss, dominant_cs, predicted_dom_cs, the group columns and, for CSD models,
            csd_vector & csd_prediction (both in probability space).
        outdir (Path): directory the two result tables are saved to.
        num_charges (int): number of charge states (classes), for the MCC.
        group_cols (tuple | list, optional): columns defining one group. Defaults to
            ("PXD_id", "raw_file_int_categ").
        seq_metric_list (list, optional): sequence-wise CSD metrics to compute (keys of
            SEQ_METRIC_FUNCTIONS); only used if the table has csd_vector & csd_prediction.
            Defaults to DEFAULT_SEQ_METRICS (the fixed set).
        cs_presence_threshold (float, optional): minimum predicted value for a CS to count as predicted, only for
            THRESHOLD_METRICS. Defaults to DEFAULT_CS_PRESENCE_THRESHOLD.
        split_single_multi_cs (bool, optional): additionally group by single- vs multi-CS sequences (column
            multi_cs, from number_diff_cs). Defaults to True.
        chunk_size (int, optional): number of sequences per metric computation batch. Defaults to 100_000.
        tag (str, optional): suffix of the output file names. Defaults to "".

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (per_seq_metrics_df, per_group_metrics_df).
            * per_seq_metrics_df: 1 row per sequence (same row order as per_seq_df): group columns,
              modified_sequence, dominant_cs, predicted_dom_cs, dom_cs_error, loss and for CSD
              number_diff_cs (from the label), multi_cs plus one column per metric.
            * per_group_metrics_df: 1 row per group (& per single/multi-CS): group columns, multi_cs, n, mean/median
              of loss, dom_cs_error and each metric (NaN values, e.g. of the ratio metrics, are skipped), and the
              MCC of the dominant CS.
        Saved as eval_metrics_per_sequence<tag>.parquet & eval_metrics_per_group<tag>.parquet in outdir.

    Author: Ayla Schröder
    """
    group_cols = list(group_cols)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    per_seq = per_seq_df.copy()

    if "predicted_dom_cs" in per_seq.columns:
        per_seq["dom_cs_error"] = per_seq["predicted_dom_cs"] - per_seq["dominant_cs"]
        value_cols = ["dom_cs_error"]
    else:
        value_cols = []
    if "loss" in per_seq.columns:
        value_cols.append("loss")

    if "csd_prediction" in per_seq_df.columns and "csd_vector" in per_seq_df.columns:
        metrics = list(seq_metric_list)
        pred_all = np.stack(per_seq_df["csd_prediction"].to_numpy())
        label_all = np.stack(per_seq_df["csd_vector"].to_numpy())
        collected = {m: [] for m in metrics}
        for start in range(0, len(per_seq_df), chunk_size):
            chunk = apply_eval_metrics_per_seq(
                predicted_label=torch.tensor(pred_all[start : start + chunk_size], dtype=torch.float32),
                actual_label=torch.tensor(label_all[start : start + chunk_size], dtype=torch.float32),
                eval_metrics_per_seq={m: [] for m in metrics},
                cs_presence_threshold=cs_presence_threshold,
            )
            for m in metrics:
                collected[m].append(torch.cat(chunk[m]).numpy())
        for m in metrics:
            per_seq[m] = np.concatenate(collected[m])
        per_seq["number_diff_cs"] = (label_all > 0).sum(axis=1)
        value_cols += metrics

    split = split_single_multi_cs and "number_diff_cs" in per_seq.columns
    if split:
        per_seq["multi_cs"] = per_seq["number_diff_cs"] > 1
    agg_cols = group_cols + (["multi_cs"] if split else [])

    per_seq.to_parquet(outdir / f"eval_metrics_per_sequence{tag}.parquet", index=False)

    if "predicted_dom_cs" in per_seq.columns:
        # per group: mean & median of the sequence-wise values, and the global dominant CS MCC
        grouped = per_seq.groupby(agg_cols)
        agg = grouped[value_cols].agg(["mean", "median"])
        agg.columns = [f"{stat}_{col}" for col, stat in agg.columns]
        per_group = agg.reset_index()
        per_group.insert(len(agg_cols), "n", grouped.size().values)

        per_group["mcc"] = [dominant_cs_mcc_of(sdf, num_charges=num_charges) for _, sdf in grouped]

        per_group.to_parquet(outdir / f"eval_metrics_per_group{tag}.parquet", index=False)

    else:
        per_group = None

    return per_seq, per_group
