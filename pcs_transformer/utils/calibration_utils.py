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
from .inference_utils import model_inference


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
) -> tuple[int, str]:
    """Calibrate the best-matching PID for a dataset whose true PXD_id is unknown to the model.

    Runs a sample of up to 1000 peptides from orig_df through the model once per PID known to the
    model (holding RID fixed at a mean RID embedding, since the true raw file is unknown too), and
    returns the PID that yields the best MCC against the true dominant_cs labels.

    Args:
        model (torch.nn.Module): trained PrecursorChargeStateTransformerEncoder (see load_model()).
        config (dict): parsed model config (see load_n_parse_config()); used for dataset/model
            hyperparameters (sequence_column, label_column, model_features, max_seq_len, alphabet,
            encoding_scheme, dataset_type, num_charges).
        outdir (Path): directory to write calibration intermediates & results to.
        orig_df (pd.DataFrame): peptides & labels for a single (PXD_id, raw_file) holdout group; must
            contain PXD_id, PXD_id_int_categ, raw_file, modified_sequence, dominant_cs.
        pids_known_to_model_map (dict): {PXD_id: PXD_id_int_categ} of PIDs known to the model, e.g.
            from build_known_pid_map(). One candidate dataset is built & scored per entry.
        mean_rid_embedding (np.ndarray): mean RID embedding to use as a stand-in for the unknown raw
            file, e.g. from compute_mean_categorical_embedding().
        random_state (int, optional): random state for peptide subsampling. Defaults to 42.
        calibration_batch_size (int, optional): batch size for the calibration ChargeStateDatasets.
            Defaults to the training batch size from config.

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
        "PXD_id",
        "raw_file",
        "modified_sequence",
        "dominant_cs",
        "mean_RID_embedding",
    ]

    # for each candidate PID, save a table of the top 1000 peptides & build its dataloader
    dataloaders = {}
    for proj, pid in pids_known_to_model_map.items():
        df = top1k.copy()
        df["orig_PXD_id"] = df["PXD_id"]
        df["orig_PXD_id_int_categ"] = df["PXD_id_int_categ"]
        df["PXD_id_int_categ"] = pid
        df["PXD_id"] = proj
        df["raw_file_int_categ"] = 0
        df["mean_RID_embedding"] = [mean_rid_embedding.copy() for _ in range(len(df))]

        file_path = (
            calibr_data_dir / f"{orig_dataset_name}_top1k_pept_w_{proj}_pid.parquet"
        )
        df.to_parquet(file_path)

        dataloaders[proj] = ChargeStateDataset(
            data_format="parquet",
            test_data_source=str(file_path),
            sequence_column=dataset_kwargs["sequence_column"],
            label_column=dataset_kwargs["label_column"],
            max_seq_len=dataset_kwargs["max_seq_len"],
            batch_size=calibration_batch_size,
            dataset_type=dataset_kwargs["dataset_type"],
            encoding_scheme=dataset_kwargs["encoding_scheme"],
            alphabet=dataset_kwargs["alphabet"],
            model_features=dataset_kwargs["model_features"],
            # ChargeStateDataset appends its internal parsing columns to whatever list it's
            # given, in place - pass a disposable copy so dataset_columns_to_keep (reused below
            # for model_inference, and across every candidate PID in this loop) stays untouched.
            dataset_columns_to_keep=list(dataset_columns_to_keep),
        )

    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss(
        reduction="none"  # instead of "mean" --> get a loss value for each sequence
    )

    # run model inference on all candidate PID datasets
    collect_all_preds = []
    for proj, dataloader in dataloaders.items():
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
        test_predictions_df["inference_pxd_id"] = proj
        test_predictions_df["inference_pid"] = pids_known_to_model_map[proj]

        collect_all_preds.append(test_predictions_df)

    # combine all full inference tables (no aggregation) & save
    all_test_preds = pd.concat(collect_all_preds)
    print(all_test_preds.shape)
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
