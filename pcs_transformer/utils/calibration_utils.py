"""PID/RID calibration & inference for datasets whose true PXD_id (project ID) is unknown to a
trained PrecursorChargeStateTransformerEncoder - e.g. holdout datasets not seen during training.

The overall workflow (see pid_calibration() and inference_utils.run_inference()):
1. pid_calibration() runs a small subset of a dataset's peptides through the model once per PID the
   model *does* know (using a fixed mean RID embedding as a stand-in for the unknown raw file), and
   picks the PID whose predictions best match the true labels.
2. inference_utils.run_inference() (which calls pid_calibration() per dataset) re-runs the full dataset using that
    calibrated PID (and the same mean RID embedding) to produce final predictions & evaluation metrics.

Author: Ayla Schröder
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dlomix.data.charge_state import ChargeStateDataset

from .config_utils import dataset_kwargs_from_config, max_residues_from_config
from .evaluation_utils import global_multiclass_classification_eval_metrices
from .loss_utils import calc_loss, initialize_loss_criterion

RESOURCES_DIR = Path(__file__).resolve().parent.parent / "resources"
KNOWN_PIDS_FILENAME = "known_pids.csv"


def split_off_too_long_peptides(orig_df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a peptide table into the peptides a model can predict & the ones longer than its maximum length.

    Args:
        orig_df (pd.DataFrame): peptide table, must contain the sequence column of the config (ProForma-like, i.e.
            modifications & termini in square brackets).
        config (dict): parsed model config (see load_n_parse_config()).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: predictable peptides, too long peptides

    Author: Ayla Schröder
    """
    sequences = orig_df[dataset_kwargs_from_config(config)["sequence_column"]]
    too_long = sequences.map(lambda seq: len(re.sub(r"\[[^\]]*\]|-", "", seq))) > max_residues_from_config(config)
    return orig_df[~too_long], orig_df[too_long]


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
    return pd.Series(known_projects.PXD_id_int_categ.values, index=known_projects.PXD_id).to_dict()


def pid_calibration(
    model: torch.nn.Module,
    config: dict,
    outdir: Path,
    orig_df: pd.DataFrame,
    pids_known_to_model_map: dict,
    mean_rid_embedding: np.ndarray | None,
    random_state: int = 42,
    calibration_batch_size: int = 8192,
    save_intermediates: bool = False,
    criterion: torch.nn.Module | None = None,
) -> tuple[int, str]:
    """Calibrate the best-matching PID for a dataset whose true PXD_id is unknown to the model.

    Runs a sample of up to 1000 peptides from orig_df through the model once per PID known to the
    model (for a model w/ RID: holding RID fixed at a mean RID embedding, since the true raw file is unknown too),
    and returns the PID that yields the best MCC against the true dominant_cs labels.

    Args:
        model (torch.nn.Module): trained PrecursorChargeStateTransformerEncoder (see load_model()).
        config (dict): parsed model config (see load_n_parse_config()); used for dataset/model
            hyperparameters (sequence_column, label_column, model_features, max_seq_len, alphabet,
            encoding_scheme, dataset_type, num_charges).
        outdir (Path): directory to write calibration intermediates & results to.
        orig_df (pd.DataFrame): peptide sequences & labels for a single (PXD_id, raw_file_int_categ) holdout group;
            must contain PXD_id, PXD_id_int_categ, raw_file_int_categ, modified_sequence, dominant_cs.
        pids_known_to_model_map (dict): {PXD_id: PXD_id_int_categ} of PIDs known to the model, e.g.
            from build_known_pid_map(). One candidate is scored per entry.
        mean_rid_embedding (np.ndarray | None): mean RID embedding to use as a stand-in for the unknown raw
            file, e.g. from compute_mean_categorical_embedding(); None for a model w/o RID (only PID as metadata).
        random_state (int, optional): random state for peptide subsampling. Defaults to 42.
        calibration_batch_size (int, optional): target number of (sequence, candidate-PID) rows per
            forward call. Internally split into `max(1, calibration_batch_size // num_candidates)`
            sequences per encoded-data chunk, each chunk combined with every candidate PID in one
            forward call - so actual forward-call size is
            `(calibration_batch_size // num_candidates) * num_candidates`, close to but not always
            exactly calibration_batch_size. Defaults to 8192 (forward-only, so well above the
            training batch size; back off on OOM).
        save_intermediates (bool, optional): whether to write the per-sequence
            (all_top1k_pept_preds.parquet) and per-candidate-PID (all_top1k_pept_set_avg.parquet)
            debug tables to calibr_data_dir. Neither is needed to compute the returned best PID -
            only enable this for debugging/inspecting individual candidates. Defaults to False.
        criterion (torch.nn.Module, optional): loss with reduction="none", only used for the
            per-sequence loss in the debug tables (selection is by MCC). Defaults to None: built
            from the config's loss section, like during training.

    Returns:
        tuple[int, str]: (best_pid, best_pxd_id) - the PXD_id_int_categ / PXD_id combination that
            achieved the highest MCC.

    Author: Ayla Schröder
    """
    dataset_kwargs = dataset_kwargs_from_config(config)
    orig_dataset_name = orig_df.PXD_id.iloc[0]

    # truncated peptides would falsify the calibration
    orig_df, _ = split_off_too_long_peptides(orig_df, config)
    if len(orig_df) == 0:
        raise ValueError(
            f"{orig_dataset_name}: all peptides are longer than the {max_residues_from_config(config)} residues "
            "the model can predict - no PID calibration possible"
        )

    # extract top 1000 peptides of orig_df based on andromeda score, if no andromeda_score, use random sampling
    if len(orig_df) > 1000:
        if "min_andromeda_score" in orig_df.columns:
            top1k = orig_df.sort_values(by="min_andromeda_score", ascending=False).iloc[:1000]
        else:
            top1k = orig_df.sample(n=1000, random_state=random_state)
    else:
        top1k = orig_df
        print("dataframe has less than 1000 peptides: ", len(orig_df))

    calibr_data_dir = outdir / "calibration_data"
    calibr_data_dir.mkdir(parents=True, exist_ok=True)

    dataset_columns_to_keep = [
        "orig_PXD_id",
        "orig_PXD_id_int_categ",
        "modified_sequence",
        "dominant_cs",
        "orig_raw_file_int_categ",
    ]

    candidate_projs = np.array(list(pids_known_to_model_map.keys()))
    candidate_pid_values = np.array(list(pids_known_to_model_map.values()))
    num_candidates = len(candidate_projs)

    # tokenize/encode the sampled peptides once via ChargeStateDataset - identical for every candidate PID.
    # PXD_id_int_categ / raw_file_int_categ are placeholders here, the real candidate PID ids are injected
    # manually into the model call below.
    df = top1k.copy()
    df["orig_PXD_id"] = df["PXD_id"]
    df["orig_PXD_id_int_categ"] = df["PXD_id_int_categ"]
    df["orig_raw_file_int_categ"] = df["raw_file_int_categ"]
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

    model_features = dataset_kwargs["model_features"]
    pid_feature_index = model_features.index("PXD_id_int_categ")
    rid_feature_index = model_features.index("raw_file_int_categ") if "raw_file_int_categ" in model_features else None
    if (rid_feature_index is None) != (mean_rid_embedding is None):
        raise ValueError("mean_rid_embedding is needed for a model w/ RID & must be None for a model w/o RID")
    n_categorical_features = sum(feature.endswith("_int_categ") for feature in model_features)

    candidate_pid_tensor = torch.tensor(candidate_pid_values, dtype=torch.int64)
    if rid_feature_index is not None:
        mean_rid_embedding_t = torch.tensor(mean_rid_embedding, dtype=torch.float32, device=device)

    # fetch the (non-tensor) kept columns once for the whole encoded dataset, sliced per chunk
    # below - mirrors the mean_RID_embedding slicing pattern already used in model_inference().
    kept_column_values = {col: np.asarray(encoded_dataset["test"][col]) for col in dataset_columns_to_keep}

    if criterion is None:
        # fallback: same criterion as during training, but per sequence (reduction="none");
        # no "loss" section in the config -> loss_method None: default loss of the model flavour
        loss_config = config.get("loss", {})
        criterion = initialize_loss_criterion(
            loss_name=loss_config.get("loss_method"),
            loss_params={**loss_config.get("loss_params", {}), "reduction": "none"},
            model_flavour=config["model"]["model_flavour"],
        )

    model.eval()
    collect_all_preds = []

    with torch.no_grad():
        for b_nr, batch in enumerate(encoded_dataset.tensor_test_data):
            seq = batch[dataset_kwargs["sequence_column"]].to(device, dtype=torch.long)
            label = batch[dataset_kwargs["label_column"]].to(device, dtype=torch.float32)
            chunk_size = seq.shape[0]
            chunk_slice = slice(b_nr * rows_per_data_chunk, b_nr * rows_per_data_chunk + chunk_size)

            # repeat the encoded sequences for every candidate PID, do 1 combined forward call
            tiled_seq = seq.repeat(num_candidates, 1)
            tiled_label = label.repeat(num_candidates, 1)
            tiled_pid_ids = candidate_pid_tensor.repeat_interleave(chunk_size).to(device)

            categorical_metadata_tensors = [None] * n_categorical_features
            categorical_metadata_tensors[pid_feature_index] = tiled_pid_ids
            provided_cat_meta_embedding = None
            if rid_feature_index is not None:
                # RID embedding is overridden via provided_cat_meta_embedding, but placeholder tensor is required
                categorical_metadata_tensors[rid_feature_index] = torch.zeros_like(tiled_pid_ids)
                provided_cat_meta_embedding = {
                    rid_feature_index: mean_rid_embedding_t.unsqueeze(0).expand(chunk_size * num_candidates, -1)
                }

            charge_prediction = model(
                src=tiled_seq,
                list_of_scalar_meta_tensors=None,
                list_of_categorical_meta_tensors=categorical_metadata_tensors,
                provided_cat_meta_embedding=provided_cat_meta_embedding,
            )
            # 1 loss value per sequence, no trimming, no weighting
            loss = calc_loss(
                charge_prediction,
                tiled_label,
                criterion,
            )

            predicted_dom_cs = torch.argmax(charge_prediction, dim=1).cpu().numpy() + 1

            def _tile_kept_column(col_name: str) -> np.ndarray:
                return np.tile(kept_column_values[col_name][chunk_slice], num_candidates)

            batch_df = pd.DataFrame(
                {
                    "loss": loss.cpu().numpy(),
                    "predicted_dom_cs": predicted_dom_cs,
                    "orig_PXD_id": _tile_kept_column("orig_PXD_id"),
                    "orig_PXD_id_int_categ": _tile_kept_column("orig_PXD_id_int_categ"),
                    "orig_raw_file_int_categ": _tile_kept_column("orig_raw_file_int_categ"),
                    "modified_sequence": _tile_kept_column("modified_sequence"),
                    "dominant_cs": _tile_kept_column("dominant_cs"),
                    "PXD_id": np.repeat(candidate_projs, chunk_size),
                    "inference_pxd_id": np.repeat(candidate_projs, chunk_size),
                    "inference_pid": np.repeat(candidate_pid_values, chunk_size),
                }
            )
            if save_intermediates:
                # only for the debug table; .tolist() on 1 row per (sequence, candidate PID) is slow
                batch_df["predicted_vector_logits"] = charge_prediction.detach().cpu().numpy().tolist()
            collect_all_preds.append(batch_df)

    # combine all full inference tables (no aggregation)
    all_test_preds = pd.concat(collect_all_preds, ignore_index=True)
    if save_intermediates:
        all_test_preds.to_parquet(calibr_data_dir / "all_top1k_pept_preds.parquet", index=False)

    del collect_all_preds

    # per PID, get MCC
    collect_avgs = []
    for inference_pid, df in all_test_preds.groupby("inference_pid"):
        model_wise_agg = {
            "inference_pxd_id": df["inference_pxd_id"].iloc[0],
            "inference_pid": inference_pid,
            "orig_PXD_id": df["orig_PXD_id"].iloc[0],
            "orig_PXD_id_int_categ": df["orig_PXD_id_int_categ"].iloc[0],
            "orig_raw_file_int_categ": df["orig_raw_file_int_categ"].iloc[0],
            "mean_loss": df["loss"].mean(),
            "median_loss": df["loss"].median(),
        }

        # prepare inputs for Multiclass classification metrics -> adjust to make them 0-based, as expected by MCC
        actual_cs = torch.tensor(df.dominant_cs.values) - 1.0  # true charge states
        pred_cs = torch.tensor(df.predicted_dom_cs.values) - 1.0  # predicted charge states

        # compute global classification metrics & add to metrics dict
        global_eval_metrics = global_multiclass_classification_eval_metrices(
            outpath=outdir,
            predicted_label=pred_cs,
            actual_label=actual_cs,
            global_eval_metrics={"mcc": 0.0},
            nr_of_charge_states=config["model"]["num_charges"],
        )
        model_wise_agg["mcc"] = global_eval_metrics["mcc"].item()
        collect_avgs.append(model_wise_agg)

    test_loss_avgs = pd.DataFrame(collect_avgs)
    test_loss_avgs = test_loss_avgs.sort_values(by="inference_pid")
    if save_intermediates:
        test_loss_avgs.to_parquet(calibr_data_dir / "all_top1k_preds_avg.parquet", index=False)

    del all_test_preds

    # return the pid resulting in best performance
    if config["model"]["model_flavour"] == "dominant":
        best_row = test_loss_avgs.loc[test_loss_avgs["mcc"].idxmax()]
    elif config["model"]["model_flavour"] == "relative":
        best_row = test_loss_avgs.loc[test_loss_avgs["mean_loss"].idxmin()]
    else:
        raise ValueError(
            f"""PID calibration only implemented for dominant CS and relative CSD flavours,
            but model flavour is {config["model"]["model_flavour"]}"""
        )

    return best_row["inference_pid"], best_row["inference_pxd_id"]


def load_known_pid_map(config: dict) -> dict:
    """Load the {PXD_id: PXD_id_int_categ} mapping of the projects (PIDs) the model was trained on.

    Only the integer PIDs (rows of the PID embedding that were actually trained) are needed for
    the PID calibration; the PXD_ids are for reporting. Source, in this order:
    1. `known_pids.csv` in the model's output dir (config["general"]["output_dir"]), written by
       train_pcs_transformer.py (see training_utils.save_known_pids());
    2. the fallback shipped with this repo, `resources/known_pids_combi40.csv`, for models trained
       before known_pids.csv was written (all of them were trained on the 40 biggest projects).

    Args:
        config (dict): parsed model config (see load_n_parse_config()).

    Returns:
        dict: {PXD_id: PXD_id_int_categ}

    Author: Ayla Schröder
    """
    model_dir_csv = Path(config["general"].get("output_dir", "")) / KNOWN_PIDS_FILENAME
    if model_dir_csv.is_file():
        csv_path = model_dir_csv
    else:
        csv_path = RESOURCES_DIR / "known_pids_combi40.csv"
    print(f"known PIDs read from: {csv_path}")

    known = pd.read_csv(csv_path)
    pid_map = pd.Series(known["PXD_id_int_categ"].values, index=known["PXD_id"]).to_dict()

    model_features = config["shared_of_data_n_training"]["model_features"]
    pid_index = model_features.index("PXD_id_int_categ")
    nr_pid_categories = config["model"]["categorical_meta_feat_nr_cat"][pid_index]
    if max(pid_map.values()) >= nr_pid_categories:
        raise ValueError(
            f"""known PIDs in {csv_path} contain PID {max(pid_map.values())},
            but the model only has {nr_pid_categories} PID embeddings"""
        )
    return pid_map
