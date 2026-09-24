"""PID/RID calibration & inference for datasets whose true PXD_id (project ID) is unknown to a
trained PrecursorChargeStateTransformerEncoder - e.g. holdout datasets not seen during training.

The overall workflow (see pid_calibration() and run_inference()):
1. pid_calibration() runs a small subset of a dataset's peptides through the model once per PID the
   model *does* know (using a fixed mean RID embedding as a stand-in for the unknown raw file), and
   picks the PID whose predictions best match the true labels.
2. run_inference() re-runs the full dataset using that calibrated PID (and the same mean RID
   embedding) to produce final predictions & evaluation metrics.

Author: Ayla Schröder
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from dlomix.data.charge_state import ChargeStateDataset

from .config_utils import dataset_kwargs_from_config
from .evaluation_utils import global_multiclass_classification_eval_metrices
from .inference_utils import _forward_and_score_batch, model_inference


def build_known_pid_map(proj_w_size_n_order: pd.DataFrame, n_known: int = 40) -> dict:
    """Build the {PXD_id: PXD_id_int_categ} mapping for the projects known to the model.

    Args:
        proj_w_size_n_order (pd.DataFrame): table with one row per project, containing at least
            "PXD_id" and "PXD_id_int_categ" columns, pre-ordered (e.g. by dataset size) so that the
            first n_known rows are the ones the model was actually trained on.
        n_known (int, optional): number of projects (from the top of proj_w_size_n_order) known to
            the model. Reflects which projects were in the training split, not a model architecture
            parameter, so it can't be derived from the model config. Defaults to 40.

    Returns:
        dict: {PXD_id: PXD_id_int_categ} for the first n_known rows.

    Author: Ayla Schröder
    """
    known_projects = proj_w_size_n_order.head(n_known)
    return pd.Series(
        known_projects.PXD_id_int_categ.values, index=known_projects.PXD_id
    ).to_dict()


def pid_calibration(
    model: torch.nn.Module,
    config: dict,
    outdir: Path,
    orig_df: pd.DataFrame,  # df w/ seq. & labels, has original PXD_id
    pids_known_to_model_map: dict,
    mean_rid_embedding: np.ndarray,
    random_state: int = 42,
    calibration_batch_size: int | None = None,
    save_intermediates: bool = False,
) -> tuple[int, str]:
    """Calibrate the best-matching PID for a dataset whose true PXD_id is unknown to the model.

    Runs a sample of up to 1000 peptides from orig_df through the model once per PID known to the
    model (holding RID fixed at a mean RID embedding, since the true raw file is unknown too), and
    returns the PID that yields the best MCC against the true dominant_cs labels.

    The peptide sample is tokenized/encoded ONCE - the encoded sequences are identical for every
    candidate PID, only the PID id fed into the model differs - then every candidate PID is
    evaluated by tiling the encoded batch across all candidates and running the model in a small
    number of large forward calls.

    Args:
        model (torch.nn.Module): trained PrecursorChargeStateTransformerEncoder (see load_model()).
        config (dict): parsed model config (see load_n_parse_config()); used for dataset/model
            hyperparameters (sequence_column, label_column, model_features, max_seq_len, alphabet,
            encoding_scheme, dataset_type, num_charges).
        outdir (Path): directory to write calibration intermediates & results to.
        orig_df (pd.DataFrame): peptides & labels for a single (PXD_id, raw_file) holdout group; must
            contain PXD_id, PXD_id_int_categ, raw_file, modified_sequence, dominant_cs.
        pids_known_to_model_map (dict): {PXD_id: PXD_id_int_categ} of PIDs known to the model, e.g.
            from build_known_pid_map(). One candidate is scored per entry.
        mean_rid_embedding (np.ndarray): mean RID embedding to use as a stand-in for the unknown raw
            file, e.g. from compute_mean_categorical_embedding().
        random_state (int, optional): random state for peptide subsampling. Defaults to 42.
        calibration_batch_size (int, optional): target number of (sequence, candidate-PID) rows per
            forward call. Internally split into `max(1, calibration_batch_size // num_candidates)`
            sequences per encoded-data chunk, each chunk combined with every candidate PID in one
            forward call - so actual forward-call size is
            `(calibration_batch_size // num_candidates) * num_candidates`, close to but not always
            exactly calibration_batch_size. Defaults to the training batch size from config.
        save_intermediates (bool, optional): whether to write the per-sequence
            (all_top1k_pept_preds.parquet) and per-candidate-PID (all_top1k_pept_set_avg.parquet)
            debug tables to calibr_data_dir. Neither is needed to compute the returned best PID -
            only enable this for debugging/inspecting individual candidates. Defaults to False.

    Returns:
        tuple[int, str]: (best_pid, best_pxd_id) - the PXD_id_int_categ / PXD_id combination that
            achieved the highest MCC.

    Author: Ayla Schröder
    """
    dataset_kwargs = dataset_kwargs_from_config(config)
    if calibration_batch_size is None:
        calibration_batch_size = dataset_kwargs["batch_size"]

    # get original dataset name
    orig_dataset_name = orig_df.PXD_id.iloc[0]

    # extract top 1000 peptides of orig_df (based on andromeda score - not possible atm for dataset repo --> use some random representatives rn)
    # TODO implement selection based on andromeda
    if len(orig_df) > 1000:
        top1k = orig_df.sample(n=1000, random_state=random_state)
    else:
        top1k = orig_df
        print("dataframe has less than 1000 peptides: ", len(orig_df))

    calibr_data_dir = outdir / "calibration_data"
    calibr_data_dir.mkdir(parents=True, exist_ok=True)

    dataset_columns_to_keep = [
        "orig_PXD_id",
        "orig_PXD_id_int_categ",
        "raw_file",
        "modified_sequence",
        "dominant_cs",
    ]

    candidate_projs = np.array(list(pids_known_to_model_map.keys()))
    candidate_pid_values = np.array(list(pids_known_to_model_map.values()))
    num_candidates = len(candidate_projs)

    # tokenize/encode the sampled peptides ONCE via a single ChargeStateDataset - identical for
    # every candidate PID. PXD_id_int_categ / raw_file_int_categ are placeholders here - never
    # read back from the encoded batch, the real candidate PID ids are injected manually into the
    # model call below.
    df = top1k.copy()
    df["orig_PXD_id"] = df["PXD_id"]
    df["orig_PXD_id_int_categ"] = df["PXD_id_int_categ"]
    df["PXD_id_int_categ"] = 0
    df["raw_file_int_categ"] = 0

    file_path = calibr_data_dir / f"{orig_dataset_name}_top1k_pept.parquet"
    df.to_parquet(file_path)

    rows_per_data_chunk = max(1, calibration_batch_size // num_candidates)

    encoded_dataset = ChargeStateDataset(
        data_format="parquet",
        test_data_source=str(file_path),
        sequence_column=dataset_kwargs["sequence_column"],
        label_column=dataset_kwargs["label_column"],
        max_seq_len=dataset_kwargs["max_seq_len"],
        batch_size=rows_per_data_chunk,
        dataset_type=dataset_kwargs["dataset_type"],
        encoding_scheme=dataset_kwargs["encoding_scheme"],
        alphabet=dataset_kwargs["alphabet"],
        model_features=dataset_kwargs["model_features"],
        dataset_columns_to_keep=list(dataset_columns_to_keep),
    )

    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss(
        reduction="none"  # instead of "mean" --> get a loss value for each sequence
    )

    # model_features is ["PXD_id_int_categ", "raw_file_int_categ"] with no scalar metadata
    # features for this model, so these indices also index directly into the categorical-only
    # tensor list the model's forward() consumes (see _forward_and_score_batch below).
    pid_feature_index = dataset_kwargs["model_features"].index("PXD_id_int_categ")
    rid_feature_index = dataset_kwargs["model_features"].index("raw_file_int_categ")

    candidate_pid_tensor = torch.tensor(candidate_pid_values, dtype=torch.int64)
    mean_rid_embedding_t = torch.tensor(
        mean_rid_embedding, dtype=torch.float32, device=device
    )

    # fetch the (non-tensor) kept columns once for the whole encoded dataset, sliced per chunk
    # below - mirrors the mean_RID_embedding slicing pattern already used in model_inference().
    kept_column_values = {
        col: np.asarray(encoded_dataset["test"][col]) for col in dataset_columns_to_keep
    }

    model.eval()
    collect_all_preds = []

    with torch.no_grad():
        for b_nr, batch in enumerate(encoded_dataset.tensor_test_data):
            seq = batch[dataset_kwargs["sequence_column"]].to(device, dtype=torch.long)
            label = batch[dataset_kwargs["label_column"]].to(
                device, dtype=torch.float32
            )
            chunk_size = seq.shape[0]
            chunk_slice = slice(
                b_nr * rows_per_data_chunk, b_nr * rows_per_data_chunk + chunk_size
            )

            # tile this chunk of encoded sequences across every candidate PID into ONE combined
            # forward call: (chunk_size * num_candidates, ...) rows, instead of 1 forward call
            # per candidate PID.
            tiled_seq = seq.repeat(num_candidates, 1)
            tiled_label = label.repeat(num_candidates, 1)
            tiled_rid_embed = mean_rid_embedding_t.unsqueeze(0).expand(
                chunk_size * num_candidates, -1
            )
            tiled_pid_ids = candidate_pid_tensor.repeat_interleave(chunk_size).to(
                device
            )
            placeholder_rid_ids = torch.zeros_like(
                tiled_pid_ids
            )  # unused: RID embedding is overridden via provided_cat_meta_embedding below

            categorical_metadata_tensors = [None, None]
            categorical_metadata_tensors[pid_feature_index] = tiled_pid_ids
            categorical_metadata_tensors[rid_feature_index] = placeholder_rid_ids

            (
                charge_prediction,
                softmax_pred,
                entmax_pred,
                batch_eval_metrics,
            ) = _forward_and_score_batch(
                pcs_transformer_encoder=model,
                seq=tiled_seq,
                label=tiled_label,
                device=device,
                criterion=criterion,
                scalar_metadata_tensors=None,
                categorical_metadata_tensors=categorical_metadata_tensors,
                provided_cat_meta_embedding={rid_feature_index: tiled_rid_embed},
                best_dense_meta=None,
                metric_list=None,
                eval_metrics_per_seq={"loss": []},
            )
            loss = batch_eval_metrics["loss"][0]

            predicted_dom_cs = torch.argmax(charge_prediction, dim=1).cpu().numpy() + 1

            def _tile_kept_column(col_name: str) -> np.ndarray:
                return np.tile(
                    kept_column_values[col_name][chunk_slice], num_candidates
                )

            batch_df = pd.DataFrame(
                {
                    "loss": loss.cpu().numpy(),
                    "predicted_dom_cs": predicted_dom_cs,
                    "predicted_vector_logits": charge_prediction.detach()
                    .cpu()
                    .numpy()
                    .tolist(),
                    "predicted_vector_softmax": softmax_pred.detach()
                    .cpu()
                    .numpy()
                    .tolist(),
                    "predicted_vector_entmax15": entmax_pred.detach()
                    .cpu()
                    .numpy()
                    .tolist(),
                    "orig_PXD_id": _tile_kept_column("orig_PXD_id"),
                    "orig_PXD_id_int_categ": _tile_kept_column("orig_PXD_id_int_categ"),
                    "raw_file": _tile_kept_column("raw_file"),
                    "modified_sequence": _tile_kept_column("modified_sequence"),
                    "dominant_cs": _tile_kept_column("dominant_cs"),
                    "PXD_id": np.repeat(candidate_projs, chunk_size),
                    "inference_pxd_id": np.repeat(candidate_projs, chunk_size),
                    "inference_pid": np.repeat(candidate_pid_values, chunk_size),
                }
            )
            collect_all_preds.append(batch_df)

    # combine all full inference tables (no aggregation)
    all_test_preds = pd.concat(collect_all_preds, ignore_index=True)
    print(all_test_preds.shape)
    if save_intermediates:
        all_test_preds.to_parquet(
            calibr_data_dir / "all_top1k_pept_preds.parquet", index=False
        )

    del collect_all_preds

    num_charges = config["model"]["num_charges"]
    global_metric_list = [
        "mcc",
    ]

    collect_avgs = []

    for inference_pid, df in all_test_preds.groupby("inference_pid"):
        model_wise_agg = {
            "inference_pxd_id": df["inference_pxd_id"].iloc[0],
            "inference_pid": inference_pid,
            "pxd_id_pid": f"{inference_pid} ({df['inference_pxd_id'].iloc[0]})",
            "mean_loss": df["loss"].mean(),
            "median_loss": df["loss"].median(),
        }

        # compute global classification metrics
        global_eval_metrics = {}
        for metric in global_metric_list:
            global_eval_metrics[metric] = 0.0

        # prepare inputs for Multiclass classification metrics -> adjust to make them 0-based, as expected by MCC
        actual_cs = torch.tensor(df.dominant_cs.values) - 1.0  # true charge states
        pred_cs = (
            torch.tensor(df.predicted_dom_cs.values) - 1.0
        )  # predicted charge states

        # compute global classification metrics & add to metrics dict
        global_eval_metrics = global_multiclass_classification_eval_metrices(
            outpath=outdir,
            predicted_label=pred_cs,
            actual_label=actual_cs,
            global_eval_metrics=global_eval_metrics,
            nr_of_charge_states=num_charges,
        )

        # add computed metrics to aggregation dict
        for metric, metric_value in global_eval_metrics.items():
            if metric == "confusion_matrix":
                continue  # skip confusion matrix in aggregation dataframe
            model_wise_agg[metric] = metric_value.item()

        collect_avgs.append(model_wise_agg)

    test_loss_avgs = pd.DataFrame(collect_avgs)
    test_loss_avgs = test_loss_avgs.sort_values(by="inference_pid")
    if save_intermediates:
        test_loss_avgs.to_parquet(
            calibr_data_dir / "all_top1k_pept_set_avg.parquet", index=False
        )

    del all_test_preds

    # return the pid resulting in best performance
    best_row = test_loss_avgs.loc[test_loss_avgs["mcc"].idxmax()]
    return best_row["inference_pid"], best_row["inference_pxd_id"]


def run_inference(
    model: torch.nn.Module,
    config: dict,
    outdir: Path,
    orig_df: pd.DataFrame,  # df w/ seq. & labels, has original PXD_id
    best_pid: int,
    best_pxd_id: str,
    mean_rid_embedding: np.ndarray,
    inference_batch_size: int | None = None,
) -> None:
    """Run final inference on a full holdout dataset using its calibrated PID.

    Args:
        model (torch.nn.Module): trained PrecursorChargeStateTransformerEncoder (see load_model()).
        config (dict): parsed model config (see load_n_parse_config()); used for dataset/model
            hyperparameters (sequence_column, label_column, model_features, max_seq_len, alphabet,
            encoding_scheme, dataset_type, num_charges).
        outdir (Path): directory to write inference intermediates & results to.
        orig_df (pd.DataFrame): peptides & labels for a single (PXD_id, raw_file) holdout group; must
            contain PXD_id, PXD_id_int_categ, raw_file, modified_sequence, dominant_cs.
        best_pid (int): calibrated PXD_id_int_categ to use, e.g. from pid_calibration().
        best_pxd_id (str): calibrated PXD_id to use, e.g. from pid_calibration().
        mean_rid_embedding (np.ndarray): mean RID embedding to use as a stand-in for the unknown raw
            file, e.g. from compute_mean_categorical_embedding().
        inference_batch_size (int, optional): batch size for the inference ChargeStateDataset.
            Defaults to the training batch size from config.

    Returns:
        None. Writes per_pept_preds.parquet & avg_preds.parquet under outdir.

    Author: Ayla Schröder
    """
    print("RUNNING INFERENCE WITH PID:", best_pid, "and PXD_id:", best_pxd_id)

    dataset_kwargs = dataset_kwargs_from_config(config)
    if inference_batch_size is None:
        inference_batch_size = dataset_kwargs["batch_size"]

    # get original dataset name
    orig_dataset_name = orig_df.PXD_id.iloc[0]

    calibr_data_dir = outdir / "complete_inference_data"
    calibr_data_dir.mkdir(parents=True, exist_ok=True)

    dataset_columns_to_keep = [
        "orig_PXD_id",
        "orig_PXD_id_int_categ",
        "PXD_id",
        "raw_file",
        "modified_sequence",
        "dominant_cs",
        "mean_RID_embedding",
    ]

    df = orig_df.copy()
    df["orig_PXD_id"] = df["PXD_id"]
    df["orig_PXD_id_int_categ"] = df["PXD_id_int_categ"]
    df["PXD_id_int_categ"] = best_pid
    df["PXD_id"] = best_pxd_id
    df["raw_file_int_categ"] = 0
    df["mean_RID_embedding"] = [mean_rid_embedding.copy() for _ in range(len(df))]
    file_path = calibr_data_dir / f"{orig_dataset_name}_w_{best_pxd_id}_pid.parquet"
    df.to_parquet(file_path)

    dataloader = ChargeStateDataset(
        data_format="parquet",
        test_data_source=str(file_path),
        sequence_column=dataset_kwargs["sequence_column"],
        label_column=dataset_kwargs["label_column"],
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
    criterion = nn.CrossEntropyLoss(
        reduction="none"  # instead of "mean" --> get a loss value for each sequence
    )

    # returns prediction & loss per sequence
    test_predictions_n_eval_per_seq = model_inference(
        pcs_transformer_encoder=model,
        hugg_dataset=dataloader,
        device=device,
        criterion=criterion,
        seq_column=dataset_kwargs["sequence_column"],
        label_column=dataset_kwargs["label_column"],
        meta_feature_names=dataset_kwargs["model_features"],
        dataset_columns_to_keep=dataset_columns_to_keep,
        metric_list=None,
    )
    test_predictions_df = pd.DataFrame(test_predictions_n_eval_per_seq)
    test_predictions_df["inference_pxd_id"] = best_pxd_id
    test_predictions_df["inference_pid"] = best_pid

    # calculate the error between dom_cs_label & dom_cs_predicted
    test_predictions_df["dom_cs_error"] = (
        test_predictions_df["predicted_dom_cs"] - test_predictions_df["dominant_cs"]
    )
    print("sequence-wise predictions:", test_predictions_df.shape)
    test_predictions_df.to_parquet(outdir / "per_pept_preds.parquet", index=False)

    model_wise_agg = {
        "mean_loss": test_predictions_df["loss"].mean(),
        "median_loss": test_predictions_df["loss"].median(),
        "stdev_loss": test_predictions_df["loss"].std(),
        "mean_dom_cs_error": test_predictions_df["dom_cs_error"].mean(),
        "median_dom_cs_error": test_predictions_df["dom_cs_error"].median(),
        "stdev_dom_cs_error": test_predictions_df["dom_cs_error"].std(),
    }

    num_charges = config["model"]["num_charges"]
    global_metric_list = [
        "mcc",
    ]

    global_eval_metrics = {}
    for metric in global_metric_list:
        global_eval_metrics[metric] = 0.0

    # prepare inputs for Multiclass classification metrics -> adjust to make them 0-based, as expected by MCC
    actual_cs = (
        torch.tensor(list(test_predictions_df.dominant_cs.values)) - 1.0
    )  # true charge states
    pred_cs = (
        torch.tensor(list(test_predictions_df.predicted_dom_cs.values)) - 1.0
    )  # predicted charge states

    # compute global classification metrics & add to metrics dict
    global_eval_metrics = global_multiclass_classification_eval_metrices(
        outpath=calibr_data_dir,
        predicted_label=pred_cs,
        actual_label=actual_cs,
        global_eval_metrics=global_eval_metrics,
        nr_of_charge_states=num_charges,
    )

    # add computed metrics to aggregation dict
    for metric, metric_value in global_eval_metrics.items():
        if metric == "confusion_matrix":
            continue  # skip confusion matrix in aggregation dataframe
        model_wise_agg[metric] = metric_value.item()

    test_loss_avgs = pd.DataFrame([model_wise_agg])
    test_loss_avgs.to_parquet(outdir / "avg_preds.parquet", index=False)

    del test_loss_avgs
    del test_predictions_df
