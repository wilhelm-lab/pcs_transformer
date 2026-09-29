"""Pytorch model inference functionality

Two levels:
* model_inference(): run a trained model on one dlomix ChargeStateDataset -> per-sequence table
  (predictions & loss).
* run_inference(): PID calibration + inference for a whole table of (holdout) datasets whose true
  PXD_id (project ID) & raw file ID is unknown to the trained model. Collects all groups in ONE per-sequence table.
  Evaluation of that table happens outside, see evaluation_utils.evaluate_predictions_per_group().

Author: Ayla Schröder
"""

import copy
import multiprocessing
import os
import shutil
import uuid
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Sequence

import datasets
import numpy as np
import pandas as pd
import torch
from dlomix.data.charge_state import ChargeStateDataset
from entmax import entmax15

from .._worker_init import silent_import_utils
from .calibration_utils import load_known_pid_map, pid_calibration
from .config_utils import dataset_kwargs_from_config
from .loss_utils import initialize_loss_criterion
from .model_utils import compute_mean_categorical_embedding
from .training_utils import metadata_tensor_collector

PREDICTIONS_FILENAME = "predictions_post_pid_calibration.parquet"


@contextmanager
def _hf_offline_and_quiet():
    """Temporarily put HF `datasets` into offline mode and hide its progress bars.

    All data here is local parquet, but every ChargeStateDataset() otherwise sends a hub request
    (download-count ping, ~0.1 s each) and prints several progress bars ("Generating test split",
    "Mapping ...", "Casting the dataset"). Restores the previous settings on exit.

    Author: Ayla Schröder
    """
    previous_offline = datasets.config.HF_HUB_OFFLINE
    previous_bars = datasets.is_progress_bar_enabled()
    datasets.config.HF_HUB_OFFLINE = True
    datasets.disable_progress_bars()
    try:
        yield
    finally:
        datasets.config.HF_HUB_OFFLINE = previous_offline
        if previous_bars:
            datasets.enable_progress_bars()


def _as_per_seq_column(t: torch.Tensor) -> np.ndarray | list[np.ndarray]:
    """Tensor (n_seq, ...) -> content for one DataFrame column, without .tolist()'s Python float per element.

    1D -> the numpy array itself; 2D -> list of 1D row views (pandas doesn't take 2D arrays as a column).
    float32 is upcast to float64, matching the values & dtype .tolist() used to produce.

    Author: Ayla Schröder
    """
    arr = t.cpu().numpy()
    if arr.dtype == np.float32:
        arr = arr.astype(np.float64)
    return arr if arr.ndim == 1 else list(arr)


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
    seq_column: str,
    label_column: str,
    meta_feature_names: Iterable,
    dataset_columns_to_keep: Iterable,
    best_dense_meta: torch.Tensor | None = None,
) -> dict:
    """Pure model inference/prediction, for application on e.g. test or validation set.

    Args:
        pcs_transformer_encoder (torch.nn.Module): Transformer model for protein charge state prediction.
        hugg_dataset (object): dlomix Charge Dataset object containing the data as 'test_data_source'.
        device (torch.device): device for model inference.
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
        dict: per sequence: "predicted_vector_logits", "predicted_vector_softmax",
            "predicted_vector_entmax15", the label (key: label_column), all dataset_columns_to_keep
            and "predicted_dom_cs" (1-based).

    Author: Ayla Schröder
    """

    pcs_transformer_encoder.eval()  # set the model to evaluation mode

    logits_predictions_vector = []
    softmax_predictions_vector = []
    entmax_predictions_vector = []
    label_vectors = []

    if "mean_RID_embedding" in dataset_columns_to_keep:
        rid_embed_whole = hugg_dataset["test"]["mean_RID_embedding"]
    elif "best_RID_embedding" in dataset_columns_to_keep:
        rid_embed_whole = hugg_dataset["test"]["best_RID_embedding"]

    if "mean_PID_embedding" in dataset_columns_to_keep:
        pid_embed_whole = hugg_dataset["test"]["mean_PID_embedding"]
    elif "best_PID_embedding" in dataset_columns_to_keep:
        pid_embed_whole = hugg_dataset["test"]["best_PID_embedding"]

    with torch.no_grad():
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

                charge_prediction = pcs_transformer_encoder(
                    src=seq,
                    list_of_scalar_meta_tensors=scalar_metadata_tensors,
                    list_of_categorical_meta_tensors=categorical_metadata_tensors,
                    provided_cat_meta_embedding=meta_embeddings_dict if len(meta_embeddings_dict) > 0 else None,
                )
            else:
                # best_dense_meta is provided
                charge_prediction = pcs_transformer_encoder(
                    src=seq,
                    provided_dense_metadata=best_dense_meta.unsqueeze(0).expand(batch_size, -1),
                )

            logits_predictions_vector.append(charge_prediction)
            softmax_predictions_vector.append(torch.nn.functional.softmax(charge_prediction, dim=-1))
            entmax_predictions_vector.append(entmax15(charge_prediction, dim=-1))

    logits_all = torch.cat(logits_predictions_vector)

    joined_predictions_per_seq = {
        # inference predictions
        "predicted_vector_logits": _as_per_seq_column(logits_all),
        "predicted_vector_softmax": _as_per_seq_column(torch.cat(softmax_predictions_vector)),
        "predicted_vector_entmax15": _as_per_seq_column(torch.cat(entmax_predictions_vector)),
        # +1 is needed, cause cs starts at 1, index is 0-based
        "predicted_dom_cs": torch.argmax(logits_all, dim=1).cpu().numpy() + 1,
        # true labels
        label_column: _as_per_seq_column(torch.cat(label_vectors)),
    }
    # other information from dataset_columns_to_keep
    for col in dataset_columns_to_keep:
        joined_predictions_per_seq[col] = hugg_dataset["test"][col]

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
        dataset_columns_to_keep=list(dataset_columns_to_keep),  # copy
    )

    device = next(model.parameters()).device

    predictions = pd.DataFrame(
        model_inference(
            pcs_transformer_encoder=model,
            hugg_dataset=dataloader,
            device=device,
            seq_column=dataset_kwargs["sequence_column"],
            label_column=label_column,
            meta_feature_names=dataset_kwargs["model_features"],
            dataset_columns_to_keep=dataset_columns_to_keep,
        )
    )
    predictions["PXD_id"] = orig_pxd_id
    predictions["raw_file_int_categ"] = orig_rid
    predictions["inference_pid"] = int(best_pid)

    if config["model"]["model_flavour"] == "relative":
        # CSD case: label & prediction as vectors in probability space
        predictions = predictions.rename(
            columns={
                label_column: "csd_vector",
                "predicted_vector_entmax15": "csd_prediction",
            }
        )
        # drop the unneeded columns
        predictions = predictions.drop(
            ["predicted_vector_logits", "predicted_vector_softmax", "mean_RID_embedding"],
            axis=1,
        )
    # elif config["model"]["model_flavour"] == "dominant":
    # TODO implement equivalently

    return predictions


def _process_groups(
    model: torch.nn.Module,
    config: dict,
    tmp_root: Path,
    jobs: list[tuple[int, str, pd.DataFrame]],
    n_groups: int,
    pids_known_to_model_map: dict,
    mean_rid_embedding: np.ndarray,
    criterion: torch.nn.Module,
    random_state: int,
    calibration_batch_size: int,
    inference_batch_size: int,
) -> list[tuple[int, pd.DataFrame]]:
    """PID calibration & inference for a list of groups, one after the other, on the device of `model`.

    Args:
        model (torch.nn.Module): trained model, already on the device to use.
        config (dict): parsed model config.
        tmp_root (Path): existing directory; every group gets its own subfolder.
        jobs (list): (position of the group in the overall group list, group name, group table).
        n_groups (int): overall number of groups, only for the progress print.
        pids_known_to_model_map, mean_rid_embedding, criterion, random_state,
        calibration_batch_size, inference_batch_size: see run_inference().

    Returns:
        list[tuple[int, pd.DataFrame]]: (position of the group, per-sequence table of the group, see _infer_group())

    Author: Ayla Schröder
    """
    results = []
    for group_pos, group_name, group_df in jobs:
        print(f"[{group_pos + 1}/{n_groups}] {group_name}: {group_df.shape}")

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
        print(f"{group_name}: RUNNING INFERENCE WITH PID:", best_pid)

        results.append(
            (
                group_pos,
                _infer_group(
                    model=model,
                    config=config,
                    tmp_dir=group_tmp_dir,
                    group_df=group_df,
                    best_pid=best_pid,
                    mean_rid_embedding=mean_rid_embedding,
                    criterion=criterion,
                    inference_batch_size=inference_batch_size,
                ),
            )
        )
    return results


def _worker_process_groups(device: str, n_threads: int, model: torch.nn.Module, **kwargs) -> list:
    """Entry point of one worker process: put the model on `device`, then run _process_groups().

    Must live at module level (picklable for the spawned process).

    Author: Ayla Schröder
    """
    torch.set_num_threads(n_threads)
    with _hf_offline_and_quiet():
        return _process_groups(model=model.to(device), **kwargs)


def _split_groups_by_size(jobs: list[tuple[int, str, pd.DataFrame]], n_workers: int) -> list[list]:
    """Distribute groups over workers so that every worker gets a similar total nr. of rows.

    Greedy: largest group first, always to the currently least loaded worker.

    Author: Ayla Schröder
    """
    buckets: list[list] = [[] for _ in range(n_workers)]
    load = [0] * n_workers
    for job in sorted(jobs, key=lambda j: len(j[2]), reverse=True):
        w = load.index(min(load))
        buckets[w].append(job)
        load[w] += len(job[2])
    return buckets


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
    devices: Sequence[str | torch.device] | None = None,
    min_groups_per_worker: int = 4,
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
        devices (Sequence[str | torch.device], optional): parallelize across groups. One worker process
            per entry, each with its own copy of the model on that device, e.g. ["cuda:0", "cuda:1"]
            or ["cpu"] * 4 (CPU cores are split evenly across the workers). Defaults to None:
            everything runs sequentially in this process, on the device the model is on.
            Parallelization only kicks in if every worker gets at least `min_groups_per_worker` groups,
            because every worker pays a fixed startup cost (spawn, model copy, CUDA init); if there
            are fewer groups, fewer workers are used, and if that leaves < 2, it runs sequentially.
            Results are identical to the sequential run, in the same order. Uses the "spawn" start
            method: in a script, call run_inference() under `if __name__ == "__main__":`.
        min_groups_per_worker (int, optional): see devices. Defaults to 4.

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
        n_groups = len(groups)
        jobs = []
        for group_pos, (group_key, group_df) in enumerate(groups):
            group_name = "_".join(str(k) for k in (group_key if isinstance(group_key, tuple) else (group_key,)))
            jobs.append((group_pos, group_name, group_df))

        shared_kwargs = dict(
            config=config,
            tmp_root=tmp_root,
            n_groups=n_groups,
            pids_known_to_model_map=pids_known_to_model_map,
            mean_rid_embedding=mean_rid_embedding,
            criterion=criterion,
            random_state=random_state,
            calibration_batch_size=calibration_batch_size,
            inference_batch_size=inference_batch_size,
        )

        n_workers = 1
        if devices is not None:
            devices = [str(d) for d in devices]
            n_workers = min(len(devices), n_groups // max(1, min_groups_per_worker))
            if n_workers < 2:
                print(
                    f"{n_groups} groups are too few to parallelize (min_groups_per_worker={min_groups_per_worker}),"
                    " running sequentially"
                )
                n_workers = 1

        if n_workers == 1:
            # the data is local: no hub pings & progress bars from HF datasets
            with _hf_offline_and_quiet():
                results = _process_groups(model=model, jobs=jobs, **shared_kwargs)
        else:
            devices = devices[:n_workers]
            n_cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
            n_threads = max(1, n_cores // n_workers)
            print(f"parallelizing {n_groups} groups over {devices} ({n_threads} torch threads each)")
            buckets = _split_groups_by_size(jobs, n_workers)
            model_copy = copy.deepcopy(model).cpu()  # workers move their own copy to their device
            ctx = multiprocessing.get_context("spawn")  # fork isn't safe with CUDA
            # one single-process pool per device: a failing worker raises in future.result(), no hang
            executors = [
                ProcessPoolExecutor(max_workers=1, mp_context=ctx, initializer=silent_import_utils) for _ in devices
            ]
            try:
                futures = [
                    ex.submit(
                        _worker_process_groups,
                        device=dev,
                        n_threads=n_threads,
                        model=model_copy,
                        jobs=bucket,
                        **shared_kwargs,
                    )
                    for ex, dev, bucket in zip(executors, devices, buckets)
                ]
                results = [res for fut in futures for res in fut.result()]
            finally:
                for ex in executors:
                    ex.shutdown(wait=True, cancel_futures=True)

        # back to the order of the groups, identical to the sequential run
        collected = [df for _, df in sorted(results, key=lambda r: r[0])]

        combined = pd.concat(collected, ignore_index=True)
        combined.to_parquet(outdir / PREDICTIONS_FILENAME, index=False)
        print("combined predictions:", combined.shape)
    finally:
        if not keep_intermediates:
            shutil.rmtree(tmp_root, ignore_errors=True)

    return combined
