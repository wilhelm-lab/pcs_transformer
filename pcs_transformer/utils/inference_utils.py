"""Pytorch model testing functionality

Author: Ayla Schröder
"""

from typing import Iterable

import numpy as np
import torch
from entmax import entmax15

from .evaluation_utils import apply_eval_metrics_per_seq
from .loss_utils import calc_loss
from .training_utils import metadata_tensor_collector


def _forward_and_score_batch(
    pcs_transformer_encoder: torch.nn.Module,
    seq: torch.Tensor,
    label: torch.Tensor,
    device: torch.device,
    criterion: torch.nn.Module,
    scalar_metadata_tensors: Iterable | None,
    categorical_metadata_tensors: Iterable | None,
    provided_cat_meta_embedding: dict | None,
    best_dense_meta: torch.Tensor | None,
    metric_list: Iterable | None,
    eval_metrics_per_seq: dict,
) -> tuple:
    """Run one forward pass + loss/metric scoring on an already-assembled batch.

    Factored out of model_inference()'s per-batch loop so callers that build batches without
    going through a dlomix ChargeStateDataset (e.g. calibration_utils.pid_calibration()'s
    candidate-PID tiling) can reuse the exact same forward/loss/metric logic instead of
    duplicating it.

    Args:
        pcs_transformer_encoder (torch.nn.Module): trained model.
        seq (torch.Tensor): token ids, shape (batch_size, seq_length), already on device.
        label (torch.Tensor): labels, batch dim matching seq, already on device.
        device (torch.device): device the model/tensors live on.
        criterion (torch.nn.Module): loss function (reduction="none" expected).
        scalar_metadata_tensors (Iterable, optional): see
            PrecursorChargeStateTransformerEncoder.forward.
        categorical_metadata_tensors (Iterable, optional): see
            PrecursorChargeStateTransformerEncoder.forward.
        provided_cat_meta_embedding (dict, optional): see
            PrecursorChargeStateTransformerEncoder.forward.
        best_dense_meta (torch.Tensor, optional): fused metadata representation shared by the
            whole batch; if given, bypasses the categorical/scalar embedding path entirely.
        metric_list (Iterable, optional): additional per-sequence metrics to compute.
        eval_metrics_per_seq (dict): dict of lists to append this batch's per-sequence "loss"
            (and any metric in metric_list) tensors to, in place.

    Returns:
        tuple: (charge_prediction, softmax_pred, entmax_pred, eval_metrics_per_seq) - logits,
            softmax & entmax15 predictions for the batch, and the (mutated) eval_metrics_per_seq.

    Author: Ayla Schröder
    """
    if best_dense_meta is None:
        charge_prediction = pcs_transformer_encoder(
            src=seq,
            list_of_scalar_meta_tensors=scalar_metadata_tensors,
            list_of_categorical_meta_tensors=categorical_metadata_tensors,
            provided_cat_meta_embedding=provided_cat_meta_embedding
            if provided_cat_meta_embedding is not None
            and len(provided_cat_meta_embedding) > 0
            else None,
        )
    else:
        batch_size = seq.shape[0]
        charge_prediction = pcs_transformer_encoder(
            src=seq,
            provided_dense_metadata=best_dense_meta.unsqueeze(0).expand(batch_size, -1),
        )

    softmax_pred = torch.nn.functional.softmax(charge_prediction, dim=-1)
    entmax_pred = entmax15(charge_prediction, dim=-1)

    # loss: 1 value per sequence;
    # * always return the WHOLE loss distribution (no loss trimming)
    # * no loss weighting during inference
    loss, _ = calc_loss(
        charge_prediction,
        label,
        criterion,
        loss_percentile_excl_from_mean=None,
        multimodal_weighting=False,
    )
    eval_metrics_per_seq["loss"].append(loss)

    if metric_list is not None:
        eval_metrics_per_seq = apply_eval_metrics_per_seq(
            predicted_label=charge_prediction,
            actual_label=label,
            eval_metrics_per_seq=eval_metrics_per_seq,
            device=device,
        )

    return charge_prediction, softmax_pred, entmax_pred, eval_metrics_per_seq


def model_inference(
    pcs_transformer_encoder: torch.nn.Module,
    hugg_dataset: object,
    device: torch.device,
    criterion: torch.nn.Module,
    seq_column: str,
    label_column: str,
    meta_feature_names: Iterable,
    dataset_columns_to_keep: Iterable,
    metric_list: Iterable = None,
    best_dense_meta: torch.Tensor | None = None,
) -> dict:
    """Model inference on e.g. test or validation set and reporting of results.

    Args:
        pcs_transformer_encoder (torch.nn.Module): Transformer model for protein charge state prediction.
        hugg_dataset (object): dlomix Charge Dataset object containing the data as 'test_data_source'.
        device (torch.device): CUDA device for model inference.
        criterion (torch.nn.Module): Loss function for model evaluation.
        seq_column (str): column name for the sequence information.
        label_column (str): column name for the label information.
        meta_feature_names (Iterable): list of metadata feature names.
        metric_list (Iterable, optional): list of evaluation metrics to apply. Defaults to None.

    Returns:
        joined_eval_metrics_per_seq (dict): predictions, labels, losses and evaluation metrics for each seq of the test set.

    Author: Ayla Schröder
    """

    pcs_transformer_encoder.eval()  # set the model to evaluation mode

    logits_predictions_vector = []
    softmax_predictions_vector = []
    entmax_predictions_vector = []
    label_vectors = []
    eval_metrics_per_seq = {
        "loss": [],
    }
    if metric_list is not None:
        for met in metric_list:
            eval_metrics_per_seq[met] = []

    if "mean_RID_embedding" in dataset_columns_to_keep:
        rid_embed_whole = hugg_dataset["test"]["mean_RID_embedding"]
    elif "best_RID_embedding" in dataset_columns_to_keep:
        rid_embed_whole = hugg_dataset["test"]["best_RID_embedding"]

    if "mean_PID_embedding" in dataset_columns_to_keep:
        pid_embed_whole = hugg_dataset["test"]["mean_PID_embedding"]
    elif "best_PID_embedding" in dataset_columns_to_keep:
        pid_embed_whole = hugg_dataset["test"]["best_PID_embedding"]

    with torch.no_grad():  # No need to compute gradients during inference
        for b_nr, batch in enumerate(hugg_dataset.tensor_test_data):
            seq = batch[seq_column]
            label = batch[label_column]
            label_vectors.append(label)
            # prepare the data for the CUDA optimized model
            seq, label = seq.to(device, dtype=torch.long), label.to(
                device, dtype=torch.float32
            )
            batch_size = seq.shape[0]

            scalar_metadata_tensors = None
            categorical_metadata_tensors = None
            meta_embeddings_dict = {}
            if best_dense_meta is None:
                # extract the metadata tensors from batch via names in metadata_col_list
                (
                    scalar_metadata_tensors,
                    categorical_metadata_tensors,
                ) = metadata_tensor_collector(batch, meta_feature_names, device)

                if "mean_RID_embedding" in dataset_columns_to_keep:
                    # mean RID embedding is provided, need to access only current batch
                    id_embed_curr_batch = rid_embed_whole[
                        b_nr * batch_size : (b_nr + 1) * batch_size
                    ]
                    meta_embeddings_dict[1] = torch.tensor(id_embed_curr_batch).to(
                        device, dtype=torch.float32
                    )  # the index of 1 assumes RID is used in combi with & after PID
                elif "best_RID_embedding" in dataset_columns_to_keep:
                    if "best_PID_embedding" not in dataset_columns_to_keep:
                        # best RID embedding is provided ALONE, need to access only current batch
                        id_embed_curr_batch = rid_embed_whole[
                            b_nr * batch_size : (b_nr + 1) * batch_size
                        ]
                        meta_embeddings_dict[0] = torch.tensor(id_embed_curr_batch).to(
                            device, dtype=torch.float32
                        )  # the index of 0 assumes RID is used alone
                    else:
                        # also best PID embedding provided
                        # best RID embedding is provided, need to access only current batch
                        id_embed_curr_batch = rid_embed_whole[
                            b_nr * batch_size : (b_nr + 1) * batch_size
                        ]
                        meta_embeddings_dict[1] = torch.tensor(id_embed_curr_batch).to(
                            device, dtype=torch.float32
                        )  # the index of 1 assumes RID is used in combi with & after PID
                        # also best PID embedding provided, need to access only current batch
                        id_embed_curr_batch2 = pid_embed_whole[
                            b_nr * batch_size : (b_nr + 1) * batch_size
                        ]
                        meta_embeddings_dict[0] = torch.tensor(id_embed_curr_batch2).to(
                            device, dtype=torch.float32
                        )

                if "mean_PID_embedding" in dataset_columns_to_keep:
                    # mean PID embedding is provided, need to access only current batch
                    id_embed_curr_batch = pid_embed_whole[
                        b_nr * batch_size : (b_nr + 1) * batch_size
                    ]
                    meta_embeddings_dict[0] = torch.tensor(id_embed_curr_batch).to(
                        device, dtype=torch.float32
                    )  # the index of 0 assumes PID is used alone or in combi with & before RID
                elif (
                    "best_PID_embedding" in dataset_columns_to_keep
                    and not "best_RID_embedding" in dataset_columns_to_keep
                ):
                    # best PID embedding is provided ALONE, need to access only current batch
                    id_embed_curr_batch = pid_embed_whole[
                        b_nr * batch_size : (b_nr + 1) * batch_size
                    ]
                    meta_embeddings_dict[0] = torch.tensor(id_embed_curr_batch).to(
                        device, dtype=torch.float32
                    )  # the index of 0 assumes PID is used alone

            (
                charge_prediction,
                softmax_pred,
                entmax_pred,
                eval_metrics_per_seq,
            ) = _forward_and_score_batch(
                pcs_transformer_encoder=pcs_transformer_encoder,
                seq=seq,
                label=label,
                device=device,
                criterion=criterion,
                scalar_metadata_tensors=scalar_metadata_tensors,
                categorical_metadata_tensors=categorical_metadata_tensors,
                provided_cat_meta_embedding=meta_embeddings_dict,
                best_dense_meta=best_dense_meta,
                metric_list=metric_list,
                eval_metrics_per_seq=eval_metrics_per_seq,
            )

            logits_predictions_vector.append(charge_prediction)
            softmax_predictions_vector.append(softmax_pred)
            entmax_predictions_vector.append(entmax_pred)

    # save predictions, losses & eval metrics for data set

    # join the lists of evaluation tensors to a numpy array --> for each metric, 1 value per sequence
    # for k, v in eval_metrics_per_seq.items():
    #     print(k, len(v), v[0].shape)
    #     print(v[0])

    joined_eval_metrics_per_seq = {}

    # for loss & for each metric, combine tensors
    for met_name, val in eval_metrics_per_seq.items():
        # convert 1D tensor to numpy, then to df - first need to move to CPU: PyTorch tensors stored on a GPU (i.e., on CUDA) are not directly compatible with NumPy
        joined_eval_metrics_per_seq[met_name] = torch.cat(val).cpu().detach().numpy()

    # add values that are lists or strings
    # inference predictions
    joined_eval_metrics_per_seq["predicted_vector_logits"] = (
        torch.cat(logits_predictions_vector).cpu().numpy().tolist()
    )
    joined_eval_metrics_per_seq["predicted_vector_softmax"] = (
        torch.cat(softmax_predictions_vector).cpu().numpy().tolist()
    )
    joined_eval_metrics_per_seq["predicted_vector_entmax15"] = (
        torch.cat(entmax_predictions_vector).cpu().numpy().tolist()
    )
    # true labels
    joined_eval_metrics_per_seq[label_column] = (
        torch.cat(label_vectors).cpu().numpy().tolist()
    )
    # other information from dataset_columns_to_keep
    for col in dataset_columns_to_keep:
        joined_eval_metrics_per_seq[col] = hugg_dataset["test"][col]

    # also annotate dominant CS; +1 is needed, cause cs starts at 1, index is 0-based
    joined_eval_metrics_per_seq["predicted_dom_cs"] = (
        np.argmax(torch.cat(logits_predictions_vector).cpu().numpy(), axis=1) + 1
    )

    return joined_eval_metrics_per_seq
