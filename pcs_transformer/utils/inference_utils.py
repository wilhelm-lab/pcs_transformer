"""Pytorch model inference functionality

Two levels:
* model_inference(): run a trained model on one dlomix ChargeStateDataset -> per-sequence table
  (predictions & loss).
* run_inference(): PID calibration + inference for a whole table of (holdout) datasets whose true
  PXD_id (project ID) & raw file ID is unknown to the trained model. Collects all groups in ONE per-sequence table.
  Evaluation of that table happens outside, see evaluation_utils.evaluate_predictions_per_group().

Author: Ayla Schröder
"""

import shutil
import uuid
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from dlomix.data.charge_state import ChargeStateDataset
from entmax import entmax15

from .calibration_utils import load_known_pid_map, pid_calibration
from .config_utils import dataset_kwargs_from_config
from .loss_utils import calc_loss, initialize_loss_criterion
from .model_utils import compute_mean_categorical_embedding
from .training_utils import metadata_tensor_collector

PREDICTIONS_FILENAME = "predictions_post_pid_calibration.parquet"


def model_inference(
    pcs_transformer_encoder: torch.nn.Module,
    hugg_dataset: object,
    device: torch.device,
    criterion: torch.nn.Module,
    seq_column: str,
    label_column: str,
    meta_feature_names: Iterable,
    dataset_columns_to_keep: Iterable,
    best_dense_meta: torch.Tensor | None = None,
) -> dict:
    """Model inference on e.g. test or validation set. Inference only, no evaluation metrics.

    Args:
        pcs_transformer_encoder (torch.nn.Module): Transformer model for protein charge state prediction.
        hugg_dataset (object): dlomix Charge Dataset object containing the data as 'test_data_source'.
        device (torch.device): device for model inference.
        criterion (torch.nn.Module): loss function used to get the per-sequence loss; must be
            initialized with reduction="none". The loss is computed over the whole dataset, without
            loss trimming and without weighting.
        seq_column (str): column name for the sequence information.
        label_column (str): column name for the label information.
        meta_feature_names (Iterable): list of metadata feature names.
        dataset_columns_to_keep (Iterable): columns of the dataset that are added to the output.
            If it contains "mean_RID_embedding" / "best_RID_embedding" (and "mean_PID_embedding" /
            "best_PID_embedding"), these per-sequence embeddings are handed over to the model
            instead of embedding the categorical RID (PID).
        best_dense_meta (torch.Tensor, optional): fused metadata representation shared by the whole
            dataset; if given, bypasses the categorical/scalar metadata embedding path.

    Returns:
        dict: per sequence: "loss", "predicted_vector_logits", "predicted_vector_softmax",
            "predicted_vector_entmax15", the label (key: label_column), all dataset_columns_to_keep
            and "predicted_dom_cs" (1-based).

    Author: Ayla Schröder
    """

    pcs_transformer_encoder.eval()  # set the model to evaluation mode

    logits_predictions_vector = []
    softmax_predictions_vector = []
    entmax_predictions_vector = []
    label_vectors = []
    losses = []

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
            seq, label = seq.to(device, dtype=torch.long), label.to(device, dtype=torch.float32)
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
                    id_embed_curr_batch = rid_embed_whole[b_nr * batch_size : (b_nr + 1) * batch_size]
                    meta_embeddings_dict[1] = torch.tensor(id_embed_curr_batch).to(
                        device, dtype=torch.float32
                    )  # the index of 1 assumes RID is used in combi with & after PID
                elif "best_RID_embedding" in dataset_columns_to_keep:
                    if "best_PID_embedding" not in dataset_columns_to_keep:
                        # best RID embedding is provided ALONE, need to access only current batch
                        id_embed_curr_batch = rid_embed_whole[b_nr * batch_size : (b_nr + 1) * batch_size]
                        meta_embeddings_dict[0] = torch.tensor(id_embed_curr_batch).to(
                            device, dtype=torch.float32
                        )  # the index of 0 assumes RID is used alone
                    else:
                        # also best PID embedding provided
                        # best RID embedding is provided, need to access only current batch
                        id_embed_curr_batch = rid_embed_whole[b_nr * batch_size : (b_nr + 1) * batch_size]
                        meta_embeddings_dict[1] = torch.tensor(id_embed_curr_batch).to(
                            device, dtype=torch.float32
                        )  # the index of 1 assumes RID is used in combi with & after PID
                        # also best PID embedding provided, need to access only current batch
                        id_embed_curr_batch2 = pid_embed_whole[b_nr * batch_size : (b_nr + 1) * batch_size]
                        meta_embeddings_dict[0] = torch.tensor(id_embed_curr_batch2).to(device, dtype=torch.float32)

                if "mean_PID_embedding" in dataset_columns_to_keep:
                    # mean PID embedding is provided, need to access only current batch
                    id_embed_curr_batch = pid_embed_whole[b_nr * batch_size : (b_nr + 1) * batch_size]
                    meta_embeddings_dict[0] = torch.tensor(id_embed_curr_batch).to(
                        device, dtype=torch.float32
                    )  # the index of 0 assumes PID is used alone or in combi with & before RID
                elif (
                    "best_PID_embedding" in dataset_columns_to_keep
                    and "best_RID_embedding" not in dataset_columns_to_keep
                ):
                    # best PID embedding is provided ALONE, need to access only current batch
                    id_embed_curr_batch = pid_embed_whole[b_nr * batch_size : (b_nr + 1) * batch_size]
                    meta_embeddings_dict[0] = torch.tensor(id_embed_curr_batch).to(
                        device, dtype=torch.float32
                    )  # the index of 0 assumes PID is used alone

            if best_dense_meta is None:
                charge_prediction = pcs_transformer_encoder(
                    src=seq,
                    list_of_scalar_meta_tensors=scalar_metadata_tensors,
                    list_of_categorical_meta_tensors=categorical_metadata_tensors,
                    provided_cat_meta_embedding=meta_embeddings_dict if len(meta_embeddings_dict) > 0 else None,
                )
            else:
                charge_prediction = pcs_transformer_encoder(
                    src=seq,
                    provided_dense_metadata=best_dense_meta.unsqueeze(0).expand(batch_size, -1),
                )

            # loss: 1 value per sequence, over the WHOLE loss distribution (no loss trimming), no loss weighting
            loss, _ = calc_loss(
                charge_prediction,
                label,
                criterion,
                loss_percentile_excl_from_mean=None,
                multimodal_weighting=False,
            )

            logits_predictions_vector.append(charge_prediction)
            softmax_predictions_vector.append(torch.nn.functional.softmax(charge_prediction, dim=-1))
            entmax_predictions_vector.append(entmax15(charge_prediction, dim=-1))
            losses.append(loss)

    joined_predictions_per_seq = {
        # 1D tensor to numpy - first need to move to CPU: PyTorch tensors stored on a GPU aren't compatible with NumPy
        "loss": torch.cat(losses).cpu().detach().numpy(),
        # inference predictions
        "predicted_vector_logits": torch.cat(logits_predictions_vector).cpu().numpy().tolist(),
        "predicted_vector_softmax": torch.cat(softmax_predictions_vector).cpu().numpy().tolist(),
        "predicted_vector_entmax15": torch.cat(entmax_predictions_vector).cpu().numpy().tolist(),
        # true labels
        label_column: torch.cat(label_vectors).cpu().numpy().tolist(),
    }
    # other information from dataset_columns_to_keep
    for col in dataset_columns_to_keep:
        joined_predictions_per_seq[col] = hugg_dataset["test"][col]

    # also annotate dominant CS; +1 is needed, cause cs starts at 1, index is 0-based
    joined_predictions_per_seq["predicted_dom_cs"] = (
        np.argmax(torch.cat(logits_predictions_vector).cpu().numpy(), axis=1) + 1
    )

    return joined_predictions_per_seq


def _infer_group(
    model: torch.nn.Module,
    config: dict,
    tmp_dir: Path,
    group_df: pd.DataFrame,
    best_pid: int,
    mean_rid_embedding: np.ndarray,
    criterion: torch.nn.Module,
    inference_batch_size: int,
) -> pd.DataFrame:
    """Run inference on one (PXD_id, raw_file_int_categ) group with its calibrated PID.

    Args:
        model (torch.nn.Module): trained PrecursorChargeStateTransformerEncoder.
        config (dict): parsed model config (see load_n_parse_config()).
        tmp_dir (Path): existing directory for the temporary dataset parquet of this group.
        group_df (pd.DataFrame): peptides & labels of the group.
        best_pid (int): calibrated PXD_id_int_categ to use.
        mean_rid_embedding (np.ndarray): mean RID embedding, stand-in for the unknown raw file.
        criterion (torch.nn.Module): loss with reduction="none".
        inference_batch_size (int): batch size of the inference ChargeStateDataset.

    Returns:
        pd.DataFrame: final per-sequence table of the group, see run_inference().

    Author: Ayla Schröder
    """
    dataset_kwargs = dataset_kwargs_from_config(config)
    label_column = dataset_kwargs["label_column"]

    # the original identifiers of the group, the inference table below carries placeholders instead
    orig_pxd_id = group_df["PXD_id"].iloc[0]
    orig_rid = group_df["raw_file_int_categ"].iloc[0]

    dataset_columns_to_keep = [
        "modified_sequence",
        "dominant_cs",
        "mean_RID_embedding",
    ]

    df = group_df.copy()
    df["PXD_id_int_categ"] = best_pid
    df["raw_file_int_categ"] = 0  # placeholder, RID embedding is handed over via mean_RID_embedding
    df["mean_RID_embedding"] = [mean_rid_embedding.copy() for _ in range(len(df))]
    file_path = tmp_dir / "group_inference_data.parquet"
    df.to_parquet(file_path)

    dataloader = ChargeStateDataset(
        data_format="parquet",
        test_data_source=str(file_path),
        sequence_column=dataset_kwargs["sequence_column"],
        label_column=label_column,
        max_seq_len=dataset_kwargs["max_seq_len"],
        batch_size=inference_batch_size,
        dataset_type=dataset_kwargs["dataset_type"],
        encoding_scheme=dataset_kwargs["encoding_scheme"],
        alphabet=dataset_kwargs["alphabet"],
        model_features=dataset_kwargs["model_features"],
        # ChargeStateDataset appends its internal parsing columns to whatever list it's given,
        # in place - pass a disposable copy so dataset_columns_to_keep (reused below for
        # model_inference) stays untouched.
        dataset_columns_to_keep=list(dataset_columns_to_keep),
    )

    device = next(model.parameters()).device

    predictions = pd.DataFrame(
        model_inference(
            pcs_transformer_encoder=model,
            hugg_dataset=dataloader,
            device=device,
            criterion=criterion,
            seq_column=dataset_kwargs["sequence_column"],
            label_column=label_column,
            meta_feature_names=dataset_kwargs["model_features"],
            dataset_columns_to_keep=dataset_columns_to_keep,
        )
    )

    result = pd.DataFrame(
        {
            "loss": predictions["loss"].values,
            "PXD_id": orig_pxd_id,
            "raw_file_int_categ": orig_rid,
            "modified_sequence": predictions["modified_sequence"].values,
            "dominant_cs": predictions["dominant_cs"].values,
            "inference_pid": int(best_pid),
            "predicted_dom_cs": predictions["predicted_dom_cs"].values,
        }
    )
    if config["model"]["model_flavour"] == "relative":
        # CSD case: label & prediction as vectors in probability space
        result["csd_vector"] = predictions[label_column].values
        result["csd_prediction"] = predictions["predicted_vector_entmax15"].values

    return result


def run_inference(
    model: torch.nn.Module,
    config: dict,
    outdir: Path,
    orig_df: pd.DataFrame,
    random_state: int = 42,
    calibration_batch_size: int = 8192,
    inference_batch_size: int = 4096,
    group_cols: Iterable[str] = ("PXD_id", "raw_file_int_categ"),
    keep_intermediates: bool = False,
) -> pd.DataFrame:
    """PID calibration & inference for datasets whose true PXD_id (project ID) is unknown to the model.

    E.g. holdout datasets not seen during training. For every group (default: PXD_id x raw file),
    pid_calibration() picks the known PID whose predictions best match the true CS labels
    (using a fixed mean RID embedding as a stand-in for the unknown raw file); then the whole group
    is run through the model with this PID (and the same mean RID embedding).

    All groups are combined into ONE per-sequence table, which is saved to
    `outdir / "predictions_post_pid_calibration.parquet"` and returned.

    Args:
        model (torch.nn.Module): trained PrecursorChargeStateTransformerEncoder (see load_model()).
        config (dict): parsed model config (see load_n_parse_config()). Model flavour "relative"
            (CSD) and "dominant" (dominant CS) are supported.
        outdir (Path): directory to save the combined predictions table to.
        orig_df (pd.DataFrame): peptides & labels of all groups; must contain the group columns,
            PXD_id, PXD_id_int_categ, raw_file_int_categ, modified_sequence, dominant_cs, the
            sequence column (config: shared_of_data_n_training > sequence_column) and the label
            column (config: shared_of_data_n_training > label_column).
        random_state (int, optional): random state for the peptide subsampling in pid_calibration().
            Defaults to 42.
        calibration_batch_size (int, optional): see pid_calibration(). Calibration & inference are
            forward-only (no backward pass, no optimizer state), so this can be well above the
            training batch size - back off on OOM. Defaults to 8192.
        inference_batch_size (int, optional): batch size for the inference ChargeStateDataset,
            same reasoning as above. Defaults to 4096.
        group_cols (Iterable[str], optional): columns defining one dataset that gets its own PID
            calibration. Defaults to ("PXD_id", "raw_file_int_categ").
        keep_intermediates (bool, optional): keep the temporary per-group files (for debugging)
            instead of deleting them. Defaults to False.

    Returns:
        pd.DataFrame: 1 row per sequence, across all groups. Columns (both model flavours):
            loss, PXD_id, raw_file_int_categ, modified_sequence, dominant_cs, inference_pid,
            predicted_dom_cs (1-based). Additionally for CSD (flavour "relative"): csd_vector
            (label) and csd_prediction (entmax15-normalized prediction, probability space).
            PXD_id & raw_file_int_categ are the original identifiers of the input data;
            inference_pid is the calibrated PXD_id_int_categ.
            "loss" is the loss function defined in the config (e.g. CRPS for CSD, cross entropy for
            dominant CS), per sequence, without loss trimming or weighting.

    Author: Ayla Schröder
    """
    flavour = config["model"]["model_flavour"]
    if flavour not in ("relative", "dominant"):
        raise NotImplementedError(
            f"""PID calibration & inference are only implemented for the model flavours
            'relative' (CSD) and 'dominant', not '{flavour}'"""
        )
    if len(orig_df) == 0:
        raise ValueError("orig_df is empty")

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    group_cols = list(group_cols)

    dataset_kwargs = dataset_kwargs_from_config(config)
    rid_index = dataset_kwargs["model_features"].index("raw_file_int_categ")
    # mean RID embedding: stand-in for the (unknown) raw file identity during PID calibration & inference
    mean_rid_embedding = compute_mean_categorical_embedding(model, rid_index)
    pids_known_to_model_map = load_known_pid_map(config)

    # same criterion as during training, but per sequence (reduction="none")
    # (no "loss" section in the config -> loss_method None: default loss of the model flavour)
    loss_config = config.get("loss", {})
    criterion = initialize_loss_criterion(
        loss_name=loss_config.get("loss_method"),
        loss_params={**loss_config.get("loss_params", {}), "reduction": "none"},
        model_flavour=flavour,
    )

    # everything temporary lives in one private folder, which is the only thing deleted afterwards
    tmp_root = outdir / f"_tmp_run_inference_{uuid.uuid4().hex[:8]}"
    tmp_root.mkdir()

    try:
        groups = list(orig_df.groupby(group_cols, sort=True))
        collected = []
        for counter, (group_key, group_df) in enumerate(groups, start=1):
            group_name = "_".join(str(k) for k in (group_key if isinstance(group_key, tuple) else (group_key,)))
            print(f"[{counter}/{len(groups)}] {group_name}: {group_df.shape}")

            group_tmp_dir = tmp_root / group_name
            group_tmp_dir.mkdir()

            best_pid, best_pxd_id = pid_calibration(
                model=model,
                config=config,
                outdir=group_tmp_dir,
                orig_df=group_df,
                pids_known_to_model_map=pids_known_to_model_map,
                mean_rid_embedding=mean_rid_embedding,
                random_state=random_state,
                calibration_batch_size=calibration_batch_size,
                criterion=criterion,
            )
            print("RUNNING INFERENCE WITH PID:", best_pid, "and PXD_id:", best_pxd_id)

            collected.append(
                _infer_group(
                    model=model,
                    config=config,
                    tmp_dir=group_tmp_dir,
                    group_df=group_df,
                    best_pid=best_pid,
                    mean_rid_embedding=mean_rid_embedding,
                    criterion=criterion,
                    inference_batch_size=inference_batch_size,
                )
            )

        combined = pd.concat(collected, ignore_index=True)
        combined.to_parquet(outdir / PREDICTIONS_FILENAME, index=False)
        print("combined predictions:", combined.shape)
    finally:
        if not keep_intermediates:
            shutil.rmtree(tmp_root, ignore_errors=True)

    return combined
