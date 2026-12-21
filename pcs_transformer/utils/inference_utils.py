"""Pytorch model inference functionality

Two levels:
* model_inference(): run a trained model on one dlomix ChargeStateDataset -> per-sequence table w/ predictions.
* run_inference(): PID (& RID) calibration + inference for a whole table of (holdout) datasets whose true
  PXD_id (project ID) & raw file ID is unknown to the trained model. Collects all groups in ONE per-sequence table.
  Evaluation of that table happens outside, see evaluation_utils.evaluate_predictions_per_group().

Author: Ayla Schröder
"""

import copy
import multiprocessing
import os
import shutil
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Sequence

import datasets
import numpy as np
import pandas as pd
import torch
from dlomix.data.charge_state import ChargeStateDataset

from .._worker_init import silent_import_utils
from .calibration_utils import (
    RID_FEATURE,
    default_criterion,
    load_known_pid_map,
    load_known_rid_map,
    pid_calibration,
    project_mean_rid_embeddings,
    rid_calibration,
    select_calibration_peptides,
    split_off_too_long_peptides,
)
from .config_utils import dataset_kwargs_from_config, max_residues_from_config
from .model_utils import compute_mean_categorical_embedding
from .training_utils import metadata_tensor_collector

PREDICTIONS_FILENAME = "predictions_post_pid_calibration.parquet"


def dataset_num_proc(num_proc: int | None = None) -> int:
    """Worker processes for encoding an inference / calibration dataset (dlomix `num_proc`).

    dlomix's default (-1) uses all CPUs of the machine (multiprocessing.cpu_count()), ignoring SLURM / cgroup CPU
    allocations, & forks that many copies of the calling process.

    Args:
        num_proc (int, optional): explicit number of processes. Defaults to None: the CPUs this process may run on
            (os.sched_getaffinity(), e.g. the CPUs of a SLURM job).

    Returns:
        int: number of processes, >= 1.

    Author: Ayla Schröder
    """
    if num_proc is not None:
        if num_proc < 1:
            raise ValueError(f"num_proc must be >= 1 or None, got {num_proc}")
        return num_proc
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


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
    float32 is upcast to float64 (the values & dtype a .tolist() conversion gives).

    Author: Ayla Schröder
    """
    arr = t.cpu().numpy()
    if arr.dtype == np.float32:
        arr = arr.astype(np.float64)
    return arr if arr.ndim == 1 else list(arr)


def _not_truncated_mask(hugg_dataset: object, seq_column: str) -> np.ndarray:
    """Which sequences of the test split were not truncated by dlomix (it keeps too long sequences in this split).

    With termini, an encoded sequence always ends w/ a C-terminus token or padding, unless it was truncated.

    Author: Ayla Schröder
    """
    encoded = np.asarray(list(hugg_dataset["test"][seq_column]))
    if not hugg_dataset.with_termini:
        return np.ones(len(encoded), dtype=bool)
    alphabet = hugg_dataset.extended_alphabet
    allowed_last_tokens = [v for k, v in alphabet.items() if k.startswith("-")] + [
        alphabet.get(str(hugg_dataset.padding_value), 0)
    ]
    return np.isin(encoded[:, -1], allowed_last_tokens)


def model_inference(
    pcs_transformer_encoder: torch.nn.Module,
    hugg_dataset: object,
    device: torch.device,
    seq_column: str,
    label_column: str,
    meta_feature_names: Iterable,
    dataset_columns_to_keep: Iterable,
    best_dense_meta: torch.Tensor | None = None,
    meta_embeddings: dict | None = None,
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
        best_dense_meta (torch.Tensor, optional): fused metadata representation shared by the whole
            dataset; if given, bypasses the categorical/scalar metadata embedding path.
        meta_embeddings (dict, optional): {categorical feature name, e.g. "raw_file_int_categ": embedding vector}
            shared by the whole dataset (e.g. the mean RID embedding), handed over to the model instead of
            embedding the feature's category; the category column is then only a placeholder. Defaults to None.

    Sequences longer than the maximum length of the model are not predicted, they are missing in the
    output & a warning reports how many. Without any predictable sequences, the output columns are empty.

    Returns:
        dict: per sequence: "predicted_vector_logits", "predicted_vector_probabilities" (the logits normalized w/
            the output normalization of the model, see PrecursorChargeStateTransformerEncoder.to_probabilities()),
            the label (key: label_column), all dataset_columns_to_keep and "predicted_dom_cs" (1-based).

    Author: Ayla Schröder
    """

    pcs_transformer_encoder.eval()  # set the model to evaluation mode

    logits_predictions_vector = []
    label_vectors = []

    not_truncated = _not_truncated_mask(hugg_dataset, seq_column)
    if not not_truncated.all():
        warnings.warn(
            f"{(~not_truncated).sum()} peptide(s) exceed the maximum length of the model "
            f"(max_seq_len={hugg_dataset.max_seq_len}) and can't be predicted, they are left out of the output."
        )

    batch_start = 0
    with torch.no_grad():
        for batch in hugg_dataset.tensor_test_data:
            # position of the current batch in the dataset (the last batch can be smaller)
            batch_end = batch_start + len(batch[seq_column])
            batch_slice = slice(batch_start, batch_end)
            batch_start = batch_end

            keep = torch.from_numpy(not_truncated[batch_slice])
            if not keep.any():
                continue

            seq = batch[seq_column][keep]
            label = batch[label_column][keep]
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
                if scalar_metadata_tensors is not None:
                    scalar_metadata_tensors = [t[keep.to(device)] for t in scalar_metadata_tensors]
                if categorical_metadata_tensors is not None:
                    categorical_metadata_tensors = [t[keep.to(device)] for t in categorical_metadata_tensors]

                if meta_embeddings:
                    # embeddings shared by the whole dataset
                    categorical = [f for f in meta_feature_names if f.endswith("_int_categ")]
                    for feature, embedding in meta_embeddings.items():
                        meta_embeddings_dict[categorical.index(feature)] = (
                            torch.as_tensor(np.asarray(embedding), dtype=torch.float32, device=device)
                            .unsqueeze(0)
                            .expand(batch_size, -1)
                        )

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

    if len(logits_predictions_vector) == 0:
        empty_columns = ["predicted_vector_logits", "predicted_vector_probabilities"]
        return {col: [] for col in [*empty_columns, "predicted_dom_cs", label_column, *dataset_columns_to_keep]}

    logits_all = torch.cat(logits_predictions_vector)

    joined_predictions_per_seq = {
        # inference predictions
        "predicted_vector_logits": _as_per_seq_column(logits_all),
        # the output normalization of the model (the same as in the loss & validation)
        "predicted_vector_probabilities": _as_per_seq_column(pcs_transformer_encoder.to_probabilities(logits_all)),
        # +1 is needed, cause cs starts at 1, index is 0-based
        "predicted_dom_cs": torch.argmax(logits_all, dim=1).cpu().numpy() + 1,
        # true labels
        label_column: _as_per_seq_column(torch.cat(label_vectors)),
    }
    # other information from dataset_columns_to_keep
    for col in dataset_columns_to_keep:
        joined_predictions_per_seq[col] = (
            hugg_dataset["test"][col]
            if not_truncated.all()
            else [value for value, keep_row in zip(hugg_dataset["test"][col], not_truncated) if keep_row]
        )

    return joined_predictions_per_seq


def load_inference_dataset(
    config: dict,
    data_source: str | Path,
    columns_to_keep: Iterable[str],
    batch_size: int = 4096,
    num_proc: int | None = None,
) -> ChargeStateDataset:
    """Encode a parquet file (w/ the sequence, label & metadata columns of the config) for inference, e.g. val data.

    Args:
        config (dict): parsed model config.
        data_source (str | Path): parquet file.
        columns_to_keep (Iterable[str]): columns of the file to add to the predictions (see predict_dataset()).
        batch_size (int, optional): inference batch size. Defaults to 4096.
        num_proc (int, optional): worker processes for encoding the dataset (dlomix `num_proc`). Defaults to
            None: the CPUs this process may run on (see dataset_num_proc()).

    Returns:
        ChargeStateDataset: the encoded data in the test split

    Author: Ayla Schröder
    """
    return ChargeStateDataset(
        test_data_source=str(data_source),
        dataset_columns_to_keep=list(columns_to_keep),
        **{**dataset_kwargs_from_config(config), "batch_size": batch_size},
        num_proc=dataset_num_proc(num_proc),
    )


def predict_dataset(
    model: torch.nn.Module,
    config: dict,
    dataset: ChargeStateDataset,
    columns_to_keep: Iterable[str],
    meta_embeddings: dict | None = None,
) -> pd.DataFrame:
    """Predict all sequences of an encoded dataset (see load_inference_dataset()), e.g. to predict the same data w/
    several models of the same data setup.

    Args:
        model (torch.nn.Module): trained model, on the device to use.
        config (dict): parsed model config.
        dataset (ChargeStateDataset): encoded data (test split).
        columns_to_keep (Iterable[str]): columns of the dataset to add to the output (the ones kept in the dataset).
        meta_embeddings (dict, optional): embeddings shared by all sequences, see model_inference(). Defaults to None.

    Returns:
        pd.DataFrame: 1 row per predicted sequence, see model_inference()

    Author: Ayla Schröder
    """
    dataset_kwargs = dataset_kwargs_from_config(config)
    return pd.DataFrame(
        model_inference(
            model,
            dataset,
            next(model.parameters()).device,
            seq_column=dataset_kwargs["sequence_column"],
            label_column=dataset_kwargs["label_column"],
            meta_feature_names=dataset_kwargs["model_features"],
            dataset_columns_to_keep=list(columns_to_keep),
            meta_embeddings=meta_embeddings,
        )
    )


def predict_parquet(
    model: torch.nn.Module,
    config: dict,
    data_source: str | Path,
    columns_to_keep: Iterable[str],
    batch_size: int = 4096,
    meta_embeddings: dict | None = None,
    num_proc: int | None = None,
) -> pd.DataFrame:
    """Predict all sequences of a parquet file: load_inference_dataset() + predict_dataset().

    Author: Ayla Schröder
    """
    dataset = load_inference_dataset(config, data_source, columns_to_keep, batch_size, num_proc=num_proc)
    return predict_dataset(model, config, dataset, columns_to_keep, meta_embeddings)


ORIG_RID_COLUMN = "_orig_raw_file_int_categ"  # the original raw file of a row, carried through the inference dataset


def _infer_group(
    model: torch.nn.Module,
    config: dict,
    tmp_dir: Path,
    group_df: pd.DataFrame,
    best_pid: int,
    mean_rid_embedding: np.ndarray | None,
    inference_batch_size: int,
    best_rid: int | None = None,
    calibration_index: pd.Index | None = None,
    num_proc: int | None = None,
) -> pd.DataFrame:
    """Run inference on one (PXD_id, raw_file_int_categ) group with its calibrated PID (& RID).

    Args:
        model (torch.nn.Module): trained PrecursorChargeStateTransformerEncoder.
        config (dict): parsed model config (see load_n_parse_config()).
        tmp_dir (Path): existing directory for the temporary dataset parquet of this group.
        group_df (pd.DataFrame): peptides & labels of the group.
        best_pid (int): calibrated PXD_id_int_categ to use (for a model w/o PID only reported).
        mean_rid_embedding (np.ndarray | None): RID embedding as stand-in for the unknown raw file (e.g. the mean
            RID embedding), used if best_rid is None; None for a model w/o RID.
        inference_batch_size (int): batch size of the inference ChargeStateDataset.
        best_rid (int, optional): calibrated raw_file_int_categ to use instead of mean_rid_embedding. Defaults to
            None.
        calibration_index (pd.Index, optional): index (in group_df) of the calibration peptides, marked in the
            column calibration_peptide. Defaults to None (column not added).
        num_proc (int, optional): worker processes for encoding the dataset (dlomix `num_proc`). Defaults to
            None: the CPUs this process may run on (see dataset_num_proc()).

    Returns:
        pd.DataFrame: final per-sequence table of the group, see run_inference().

    Author: Ayla Schröder
    """
    dataset_kwargs = dataset_kwargs_from_config(config)
    label_column = dataset_kwargs["label_column"]

    # the original identifiers, the model inputs below carry the calibrated ones (or placeholders) instead; the raw
    # file per row (a group, e.g. 1 project, can span several raw files)
    orig_pxd_id = group_df["PXD_id"].iloc[0]
    dataset_columns_to_keep = ["modified_sequence", "dominant_cs", ORIG_RID_COLUMN]

    df = group_df.copy()
    df[ORIG_RID_COLUMN] = df["raw_file_int_categ"]
    df["PXD_id_int_categ"] = best_pid
    meta_embeddings = None
    if best_rid is not None:
        df["raw_file_int_categ"] = best_rid
    elif mean_rid_embedding is not None:
        df["raw_file_int_categ"] = 0  # placeholder, the RID embedding is handed over via meta_embeddings
        meta_embeddings = {"raw_file_int_categ": mean_rid_embedding}
    if calibration_index is not None:
        df["calibration_peptide"] = df.index.isin(calibration_index)
        dataset_columns_to_keep.append("calibration_peptide")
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
        num_proc=dataset_num_proc(num_proc),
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
            meta_embeddings=meta_embeddings,
        )
    )
    predictions["PXD_id"] = orig_pxd_id
    predictions["raw_file_int_categ"] = predictions.pop(ORIG_RID_COLUMN)
    predictions["inference_pid"] = int(best_pid)
    if best_rid is not None:
        predictions["inference_rid"] = int(best_rid)

    if config["model"]["model_flavour"] == "relative":
        # CSD case: label & prediction as vectors in probability space
        predictions = predictions.rename(
            columns={
                label_column: "csd_vector",
                "predicted_vector_probabilities": "csd_prediction",
            }
        )
        predictions = predictions.drop(["predicted_vector_logits"], axis=1)
    elif config["model"]["model_flavour"] == "dominant":
        # dominant CS case: drop the unneeded columns
        predictions = predictions.drop(["predicted_vector_logits", "predicted_vector_probabilities"], axis=1)
    else:
        raise NotImplementedError("so far only dominant CS and CSD (relative) flavours are supported")

    return predictions


def _process_groups(
    model: torch.nn.Module,
    config: dict,
    tmp_root: Path,
    jobs: list[tuple[int, str, pd.DataFrame]],
    n_groups: int,
    pids_known_to_model_map: dict,
    mean_rid_embedding: np.ndarray | dict | None,
    criterion: torch.nn.Module,
    random_state: int,
    calibration_batch_size: int,
    inference_batch_size: int,
    keep_intermediates: bool = False,
    known_rid_map: pd.DataFrame | None = None,
    calibrate_rid: bool = False,
    n_calibration_peptides: int = 500,
    calibration_peptide_selection: str = "random",
    selection_metric: str | None = None,
    num_proc: int | None = None,
) -> list[tuple[int, pd.DataFrame]]:
    """PID (& RID) calibration & inference for a list of groups, one after the other, on the device of `model`.

    Args:
        model (torch.nn.Module): trained model, already on the device to use.
        config (dict): parsed model config.
        tmp_root (Path): existing directory; every group gets its own subfolder.
        jobs (list): (position of the group in the overall group list, group name, group table).
        n_groups (int): overall number of groups, only for the progress print.
        mean_rid_embedding (np.ndarray | dict | None): RID stand-in, 1 embedding for all projects or
            {PXD_id_int_categ: embedding} per project, see pid_calibration().
        known_rid_map (pd.DataFrame, optional): known RIDs w/ their project (see load_known_rid_map()), needed for
            calibrate_rid.
        pids_known_to_model_map, criterion, random_state, calibration_batch_size, inference_batch_size,
        keep_intermediates, calibrate_rid, n_calibration_peptides, calibration_peptide_selection,
        selection_metric, num_proc: see run_inference().

    Returns:
        list[tuple[int, pd.DataFrame]]: (position of the group, per-sequence table of the group, see _infer_group())

    Author: Ayla Schröder
    """
    has_pid = "PXD_id_int_categ" in (dataset_kwargs_from_config(config)["model_features"] or [])
    calibration_kwargs = dict(
        model=model,
        config=config,
        random_state=random_state,
        calibration_batch_size=calibration_batch_size,
        save_intermediates=keep_intermediates,
        criterion=criterion,
        n_calibration_peptides=n_calibration_peptides,
        calibration_peptide_selection=calibration_peptide_selection,
        selection_metric=selection_metric,
        num_proc=num_proc,
    )
    results = []
    for group_pos, group_name, group_df in jobs:
        print(f"[{group_pos + 1}/{n_groups}] {group_name}: {group_df.shape}")

        group_tmp_dir = tmp_root / group_name
        group_tmp_dir.mkdir(parents=True, exist_ok=True)

        # the same calibration peptides for the PID & the RID calibration, marked in the output
        calibration_df = select_calibration_peptides(
            group_df, n_calibration_peptides, calibration_peptide_selection, random_state
        )
        best_pid, best_pxd_id = pid_calibration(
            outdir=group_tmp_dir,
            orig_df=calibration_df,
            pids_known_to_model_map=pids_known_to_model_map,
            mean_rid_embedding=mean_rid_embedding,
            **calibration_kwargs,
        )
        calibration_index = calibration_df.index  # PID (& RID) calibration peptides, marked in the output
        group_mean_rid_embedding = (
            mean_rid_embedding[best_pid] if isinstance(mean_rid_embedding, dict) else mean_rid_embedding
        )
        if not calibrate_rid:
            print(f"{group_name}: RUNNING INFERENCE WITH PID:", best_pid)
            subgroups = [(group_name, group_df, None)]
        else:
            candidate_rids = known_rid_map.loc[known_rid_map.PXD_id_int_categ == best_pid, "raw_file_int_categ"]

            def calibrate_rid_on(calibration_rows: pd.DataFrame, outdir: Path) -> int:
                return rid_calibration(
                    outdir=outdir,
                    orig_df=calibration_rows,
                    candidate_rids=candidate_rids,
                    pid=best_pid if has_pid else None,
                    **calibration_kwargs,
                )

            # the RID is always calibrated per raw file (a raw file needs its own RID), on n_calibration_peptides
            # calibration peptides of the raw file (w/ groups per raw file: the ones of the PID calibration)
            raw_files = list(group_df.groupby(RID_FEATURE, sort=True))
            subgroups = []
            for raw_file, sub_df in raw_files:
                sub_name = group_name if len(raw_files) == 1 else f"{group_name} raw file {raw_file}"
                sub_calibration = select_calibration_peptides(
                    sub_df, n_calibration_peptides, calibration_peptide_selection, random_state
                )
                sub_tmp_dir = group_tmp_dir / f"rid_calibration_{raw_file}"
                sub_tmp_dir.mkdir(parents=True, exist_ok=True)
                subgroups.append((sub_name, sub_df, calibrate_rid_on(sub_calibration, sub_tmp_dir)))
                calibration_index = calibration_index.union(sub_calibration.index)
            for sub_name, _, best_rid in subgroups:
                print(
                    f"{sub_name}: RUNNING INFERENCE WITH PID: {best_pid} ({best_pxd_id}), RID: {best_rid} "
                    f"(of {len(candidate_rids)} candidates)"
                )

        group_predictions = []
        for sub_pos, (_, sub_df, best_rid) in enumerate(subgroups):
            sub_tmp_dir = group_tmp_dir / f"_inference_{sub_pos}"
            sub_tmp_dir.mkdir(parents=True, exist_ok=True)
            group_predictions.append(
                _infer_group(
                    model=model,
                    config=config,
                    tmp_dir=sub_tmp_dir,
                    group_df=sub_df,
                    best_pid=best_pid,
                    mean_rid_embedding=group_mean_rid_embedding,
                    inference_batch_size=inference_batch_size,
                    best_rid=best_rid,
                    calibration_index=calibration_index,
                    num_proc=num_proc,
                )
            )
        results.append(
            (
                group_pos,
                group_predictions[0]
                if len(group_predictions) == 1
                else pd.concat(group_predictions, ignore_index=True),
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
    project_mean_rid: bool = False,
    calibrate_rid: bool = False,
    n_calibration_peptides: int = 500,
    calibration_peptide_selection: str = "random",
    selection_metric: str | None = None,
    num_proc: int | None = None,
) -> pd.DataFrame:
    """PID (& RID) calibration & inference for datasets whose true PXD_id (project ID) is unknown to the model.

    E.g. holdout datasets not seen during training. For every group (default: PXD_id x raw file),
    pid_calibration() picks the known PID whose predictions best match the true CS labels
    (using a fixed RID embedding as a stand-in for the unknown raw file: the mean of all learned RID embeddings or,
    w/ project_mean_rid, the mean RID embedding of the candidate project's raw files); then the whole group
    is run through the model with this PID (and the same RID embedding). With calibrate_rid, rid_calibration()
    additionally picks the best of the known raw files of the calibrated project (on the same calibration
    peptides) & the group is run w/ this PID & RID. A model w/o RID (only PID as metadata) is calibrated & run w/
    the PID alone; a model w/o PID (only RID) represents every project by the mean RID embedding of its raw files.
    Peptides longer than the maximum length of the model are not predicted:
    they are missing in the output & a warning reports how many.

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
        project_mean_rid (bool, optional): model w/ PID & RID: in the PID calibration (& the inference w/o
            calibrate_rid), represent the unknown raw file by the mean RID embedding of the candidate project's
            raw files instead of the mean of all learned RID embeddings. Always the case for a model w/o PID.
            Defaults to False.
        calibrate_rid (bool, optional): model w/ RID: after the PID calibration, calibrate the RID among the
            known raw files of the calibrated project (see load_known_rid_map()). Always per raw file
            (raw_file_int_categ), also if a group (group_cols, e.g. PXD_id) spans several raw files: on
            n_calibration_peptides calibration peptides of the raw file (selected as for the PID calibration; w/
            groups per raw file the same ones). calibration_peptide marks the PID & the RID calibration peptides.
            Defaults to False.
        n_calibration_peptides (int, optional): number of calibration peptides per group (PID calibration) & per
            raw file (RID calibration), see select_calibration_peptides(). Defaults to 500.
        calibration_peptide_selection (str, optional): "random" (random_state) or "top_andromeda", see
            select_calibration_peptides(). Defaults to "random".
        selection_metric (str, optional): "mean_loss", "rps_macro" or "mcc" on the calibration peptides, see
            select_best_candidate(). Defaults to None: calibration_utils.default_selection_metric() - "rps_macro" (the
            early stopping score) for CSD (relative) models, "mean_loss" otherwise.
        num_proc (int, optional): worker processes for encoding the dataset (dlomix `num_proc`). Defaults to
            None: the CPUs this process may run on (see dataset_num_proc()), per worker.

    Returns:
        pd.DataFrame: 1 row per sequence, across all groups. Columns (both model flavours):
            PXD_id, raw_file_int_categ, modified_sequence, dominant_cs, calibration_peptide, inference_pid,
            predicted_dom_cs (1-based); w/ calibrate_rid also inference_rid. Additionally for CSD (flavour
            "relative"): csd_vector (label) and csd_prediction (prediction in probability space, w/ the output
            normalization of the model: config model > output_normalization).
            PXD_id & raw_file_int_categ are the original identifiers of the input data;
            inference_pid (inference_rid) is the calibrated PXD_id_int_categ (raw_file_int_categ);
            calibration_peptide marks the peptides used for the calibration (evaluate on the others for an
            unbiased evaluation).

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

    # too long peptides would get truncated by dlomix --> no predictions for them
    orig_df, too_long = split_off_too_long_peptides(orig_df, config)
    if len(too_long) > 0:
        warnings.warn(
            f"{len(too_long)} peptide(s) longer than the {max_residues_from_config(config)} residues the model can "
            "predict were observed, they are not predicted & missing in the output."
        )
    if len(orig_df) == 0:
        columns = [
            "PXD_id",
            "raw_file_int_categ",
            "modified_sequence",
            "dominant_cs",
            "calibration_peptide",
            "inference_pid",
            "predicted_dom_cs",
        ] + (["inference_rid"] if calibrate_rid else [])
        return pd.DataFrame(columns=columns + (["csd_vector", "csd_prediction"] if flavour == "relative" else []))

    model_features = dataset_kwargs_from_config(config)["model_features"] or []
    has_pid, has_rid = "PXD_id_int_categ" in model_features, "raw_file_int_categ" in model_features
    if calibrate_rid and not has_rid:
        raise ValueError("calibrate_rid needs a model w/ RID")
    # known raw files w/ their project: for the project-specific mean RID embeddings & the RID calibration
    known_rid_map = (
        load_known_rid_map(config) if has_rid and (project_mean_rid or calibrate_rid or not has_pid) else None
    )
    # RID embedding: stand-in for the (unknown) raw file identity during PID calibration & inference;
    # None for a model w/o RID (only PID as metadata)
    if not has_rid:
        mean_rid_embedding = None
    elif project_mean_rid or not has_pid:
        mean_rid_embedding = project_mean_rid_embeddings(model, config, known_rid_map)
    else:
        mean_rid_embedding = compute_mean_categorical_embedding(model, model_features.index("raw_file_int_categ"))
    pids_known_to_model_map = load_known_pid_map(config)

    # same criterion as during training, but per sequence (reduction="none"), needed for the calibration
    criterion = default_criterion(config)

    # everything temporary lives in one private folder, which is the only thing deleted afterwards
    tmp_root = outdir / "_tmp_run_inference"
    tmp_root.mkdir(parents=True, exist_ok=True)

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
            keep_intermediates=keep_intermediates,
            known_rid_map=known_rid_map,
            calibrate_rid=calibrate_rid,
            n_calibration_peptides=n_calibration_peptides,
            calibration_peptide_selection=calibration_peptide_selection,
            selection_metric=selection_metric,
            num_proc=num_proc,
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
