"""Pytorch model testing functionality

Author: Ayla Schröder
"""

from typing import Iterable

import numpy as np
import torch

from .evaluation_utils import apply_eval_metrics_per_seq
from .loss_utils import calc_loss
from .training_utils import metadata_tensor_collector


def test_model_n_report(
    pcs_transformer_encoder: torch.nn.Module,
    hugg_dataset: object,
    device: torch.device,
    criterion: torch.nn.Module,
    seq_column: str,
    label_column: str,
    meta_feature_names: Iterable,
    meta_integration_way: str,
    metric_list: Iterable = None,
) -> dict:
    """Model inference on test set and reporting of results.

    Args:
        pcs_transformer_encoder (torch.nn.Module): Transformer model for protein charge state prediction.
        hugg_dataset (object): dlomix Charge Dataset object containing the test data.
        device (torch.device): CUDA device for model inference.
        criterion (torch.nn.Module): Loss function for model evaluation.
        seq_column (str): column name for the sequence information.
        label_column (str): column name for the label information.
        meta_feature_names (Iterable): list of metadata feature names.
        meta_integration_way (str): integration method for metadata features. Input to the model.
        metric_list (Iterable, optional): list of evaluation metrics to apply. Defaults to None.

    Returns:
        joined_eval_metrics_per_seq (dict): predictions, labels, losses and evaluation metrics for each seq of the test set.

    Author: Ayla Schröder
    """

    pcs_transformer_encoder.eval()  # set the model to evaluation mode

    test_predictions_vector = []
    eval_metrics_per_seq = {
        "test_loss": [],
    }
    if metric_list is not None:
        for met in metric_list:
            eval_metrics_per_seq[f"test_{met}"] = []

    with torch.no_grad():  # No need to compute gradients during inference
        for batch in hugg_dataset.tensor_test_data:
            test_seq = batch[seq_column]
            test_label = batch[label_column]
            # prepare the data for the CUDA optimized model
            test_seq, test_label = test_seq.to(device, dtype=torch.long), test_label.to(
                device, dtype=torch.float32
            )

            # extract the metadata tensors from batch via names in metadata_col_list
            (
                test_scalar_metadata_tensors,
                test_categorical_metadata_tensors,
                _,
            ) = metadata_tensor_collector(batch, meta_feature_names, device)

            test_charge_prediction = pcs_transformer_encoder(
                src=test_seq,
                list_of_scalar_meta_tensors=test_scalar_metadata_tensors,
                list_of_categorical_meta_tensors=test_categorical_metadata_tensors,
                meta_integration_way=meta_integration_way,
            )
            test_predictions_vector.append(test_charge_prediction)

            # loss: 1 value per sequence; always return the WHOLE loss distribution (no better 99% quantile filtering o.ä.)
            # (default for param loss_percentile_excl_from_mean is None)
            eval_metrics_per_seq["test_loss"].append(
                calc_loss(
                    test_charge_prediction,
                    test_label,
                    criterion,
                    loss_percentile_excl_from_mean=None,
                )
            )

            # calculate eval metrics per sequence
            if metric_list is not None:
                eval_metrics_per_seq = apply_eval_metrics_per_seq(
                    predicted_label=test_charge_prediction,
                    actual_label=test_label,
                    eval_metrics_per_seq=eval_metrics_per_seq,
                    metric_list=metric_list,
                    device=device,
                    split="test",
                )

    # save predictions, losses & eval metrics for test set

    # join the lists of tensors to a numpy array --> for each metric, 1 value per sequence
    joined_eval_metrics_per_seq = {
        # convert 1D tensor to numpy, then to df - first need to move to CPU: PyTorch tensors stored on a GPU (i.e., on CUDA) are not directly compatible with NumPy
        key: torch.cat(val).cpu().detach().numpy()
        for key, val in eval_metrics_per_seq.items()
    }
    # add values that are lists or strings
    joined_eval_metrics_per_seq["predicted_vector"] = (
        torch.cat(test_predictions_vector).cpu().numpy().tolist()
    )
    joined_eval_metrics_per_seq["label_cs_vector"] = hugg_dataset["test"][label_column]
    joined_eval_metrics_per_seq["label_dominant_cs"] = hugg_dataset["test"][
        "dominant_cs"
    ]
    joined_eval_metrics_per_seq["modified_sequence"] = hugg_dataset["test"][
        "modified_sequence"
    ]
    joined_eval_metrics_per_seq["PXD_ids"] = hugg_dataset["test"]["PXD_id"]

    if "dominant" in label_column:
        # for classification; +1 is needed, cause cs starts at 1, index is 0-based
        joined_eval_metrics_per_seq["predicted_dom_cs"] = (
            np.argmax(torch.cat(test_predictions_vector).cpu().numpy(), axis=1) + 1
        )

    return joined_eval_metrics_per_seq
