"""PID/RID calibration & inference for datasets whose true PXD_id (project ID) & raw file are unknown to a
trained PrecursorChargeStateTransformerEncoder - e.g. holdout datasets not seen during training.

The overall workflow (see pid_calibration(), rid_calibration() and inference_utils.run_inference()):
1. pid_calibration() runs a small subset of a dataset's peptides through the model once per project (PID) the
   model *does* know and picks the PID whose predictions best match the true labels. The unknown raw file is
   represented by a fixed RID embedding: the mean of all learned RID embeddings, or the mean of the RID embeddings
   of the candidate project's raw files. For a model w/ RID but w/o PID, the projects are represented by the mean
   RID embedding of their raw files only.
2. optionally, rid_calibration() picks the raw file (RID) of the calibrated project whose predictions best match
   the same calibration peptides.
3. inference_utils.run_inference() (which calls both per dataset) re-runs the full dataset using the calibrated
   PID (and RID) to produce the final predictions.

Both calibrations are built on the same 2 building blocks, which can also be used directly, e.g. to score many
metadata candidates on many peptides at once:
* predict_metadata_candidates(): predictions of every peptide w/ every metadata candidate
* score_metadata_candidates(): loss & MCC of every candidate on labelled peptides

Author: Ayla Schröder
"""

import re
import tempfile
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from dlomix.data.charge_state import ChargeStateDataset

from .config_utils import dataset_kwargs_from_config, max_residues_from_config
from .evaluation_utils import dominant_cs_mcc, number_diff_cs_of, ranked_probability_score
from .loss_utils import calc_loss, initialize_loss_criterion
from .model_utils import compute_mean_categorical_embedding, get_categorical_embedding_weights
from .training_utils import csd_monitor_score

RESOURCES_DIR = Path(__file__).resolve().parent.parent / "resources"
KNOWN_PIDS_FILENAME = "known_pids.csv"
KNOWN_RIDS_FILENAME = "known_rids.csv"
# fallbacks shipped w/ this repo: the projects & raw files of the combi40 training data (groundtruth_data_choices_Nov26,
# one_seq_per_raw; the project-level data one_seq_per_proj has the same PID coding)
FALLBACK_KNOWN_PIDS_CSV = RESOURCES_DIR / "known_pids_combi40.csv"
FALLBACK_KNOWN_RIDS_CSV = RESOURCES_DIR / "known_rids_combi40.csv"
PID_FEATURE = "PXD_id_int_categ"
RID_FEATURE = "raw_file_int_categ"
CALIBRATION_PEPTIDE_SELECTIONS = ("top_andromeda", "random")
# rps_macro: the loss-independent score of the early stopper of CSD models (training_utils.csd_monitor_score()), lower =
# better
SELECTION_METRICS = ("mcc", "mean_loss", "rps_macro")
# calibration levels of select_calibration_levels()
CALIBRATION_LEVELS = ("L0", "L1a", "L1b", "L2")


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


def select_calibration_peptides(
    orig_df: pd.DataFrame,
    n_calibration_peptides: int = 500,
    calibration_peptide_selection: str = "random",
    random_state: int = 42,
) -> pd.DataFrame:
    """Select the peptides of one dataset (e.g. 1 raw file) used for the calibration.

    Args:
        orig_df (pd.DataFrame): peptides & labels of the dataset.
        n_calibration_peptides (int, optional): number of calibration peptides; datasets w/ at most this many
            peptides are used completely. Defaults to 500.
        calibration_peptide_selection (str, optional): "random" (random subset, `random_state`) or "top_andromeda"
            (the peptides w/ the highest min_andromeda_score; not recommended: biased, e.g. towards 2+ & longer
            peptides, so the calibration doesn't fit the other peptides). Defaults to "random".
        random_state (int, optional): random state of the random selection. Defaults to 42.

    Returns:
        pd.DataFrame: the calibration peptides (rows of orig_df, index kept)

    Author: Ayla Schröder
    """
    if calibration_peptide_selection not in CALIBRATION_PEPTIDE_SELECTIONS:
        raise ValueError(
            f"calibration_peptide_selection must be one of {CALIBRATION_PEPTIDE_SELECTIONS}, "
            f"not {calibration_peptide_selection}"
        )
    if len(orig_df) <= n_calibration_peptides:
        return orig_df
    if calibration_peptide_selection == "top_andromeda":
        if "min_andromeda_score" not in orig_df.columns:
            raise ValueError("calibration_peptide_selection 'top_andromeda' needs a min_andromeda_score column")
        return orig_df.sort_values(by="min_andromeda_score", ascending=False).iloc[:n_calibration_peptides]
    return orig_df.sample(n=n_calibration_peptides, random_state=random_state)


def default_criterion(config: dict) -> torch.nn.Module:
    """Same loss criterion as during training, but per sequence (reduction="none").

    No "loss" section in the config -> loss_method None: default loss of the model flavour. CSD: w/ the output
    normalization of the model (model > output_normalization, see config_utils.resolve_output_normalization()).

    Author: Ayla Schröder
    """
    loss_config = config.get("loss", {})
    return initialize_loss_criterion(
        loss_name=loss_config.get("loss_method"),
        loss_params={**loss_config.get("loss_params", {}), "reduction": "none"},
        model_flavour=config["model"]["model_flavour"],
        output_normalization=config["model"].get("output_normalization"),
    )


def default_selection_metric(config: dict) -> str:
    """Default metric of the candidate selection (select_best_candidate()) per model flavour: CSD (relative) models
    "rps_macro" (the early stopping score of the training, see training_utils.csd_monitor_score()), else "mean_loss"
    (the loss of the training, e.g. the cross entropy of dominant CS models).

    Author: Ayla Schröder
    """
    return "rps_macro" if config["model"]["model_flavour"] == "relative" else "mean_loss"


def _categorical_features(config: dict) -> list[str]:
    """the categorical metadata features of the model, in the order of the model's embedding layers"""
    return [f for f in (dataset_kwargs_from_config(config)["model_features"] or []) if f.endswith("_int_categ")]


def predict_metadata_candidates(
    model: torch.nn.Module,
    config: dict,
    orig_df: pd.DataFrame,
    candidates: dict,
    batch_size: int = 8192,
    tmp_dir: Path | None = None,
    columns_to_keep: Sequence[str] = (),
    num_proc: int | None = None,
) -> tuple[torch.Tensor, dict]:
    """Predictions of every peptide of orig_df w/ every metadata candidate (forward only, frozen model).

    A candidate is 1 value per categorical metadata feature of the model, e.g. (PID, RID) for a PID & RID model:
    either a category (the learned embedding of that category is used) or any embedding vector (e.g. a mean
    embedding). The encoded sequences are tiled over all candidates, `batch_size` (sequence, candidate) rows per
    forward call.

    Args:
        model (torch.nn.Module): trained PrecursorChargeStateTransformerEncoder (see load_model()), w/o scalar
            metadata.
        config (dict): parsed model config (see load_n_parse_config()).
        orig_df (pd.DataFrame): peptides, must contain the sequence & the label column of the config. Peptides
            longer than the maximum length of the model aren't allowed (see split_off_too_long_peptides()).
        candidates (dict): {categorical feature name, e.g. "PXD_id_int_categ": candidate values}, 1 entry per
            categorical feature of the model, all w/ the same number of candidates n_candidates. Values: 1D
            integer array of categories (n_candidates,) or 2D array of embeddings (n_candidates, embedding dim).
        batch_size (int, optional): target nr. of (sequence, candidate) rows per forward call, see
            pid_calibration(). Defaults to 8192.
        tmp_dir (Path, optional): existing directory for the temporary dataset file. Defaults to None: a
            temporary directory that is deleted afterwards.
        columns_to_keep (Sequence[str], optional): columns of orig_df that are returned in dataset order (e.g. to
            align the predictions w/ the input). Defaults to ().
        num_proc (int, optional): worker processes for encoding the dataset (dlomix `num_proc`). Defaults to
            None: the CPUs this process may run on (see inference_utils.dataset_num_proc()).

    Returns:
        tuple[torch.Tensor, dict]:
            logits, shape (n_sequences, n_candidates, num_charges), on the CPU, rows in the order of orig_df
            {column: values} of the label column (shape (n_sequences, num_charges)) & of columns_to_keep

    Author: Ayla Schröder
    """
    # inference_utils imports this module, so a module-level import would be circular
    from .inference_utils import dataset_num_proc

    dataset_kwargs = dataset_kwargs_from_config(config)
    seq_column, label_column = dataset_kwargs["sequence_column"], dataset_kwargs["label_column"]
    features = _categorical_features(config)
    if set(candidates) != set(features):
        raise ValueError(f"candidates must have 1 entry per categorical feature of the model {features}")
    if config["model"].get("scalar_meta_features_count", 0):
        raise NotImplementedError("metadata candidates are only implemented for models w/o scalar metadata")
    _, too_long = split_off_too_long_peptides(orig_df, config)
    if len(too_long) > 0:
        raise ValueError(f"{len(too_long)} peptide(s) are longer than the model can predict, split them off first")

    device = next(model.parameters()).device
    # every candidate as embedding: a category is replaced by its learned embedding (= what the embedding layer
    # returns for it)
    candidate_embeddings = []
    for idx, feature in enumerate(features):
        values = np.array(candidates[feature])  # copy: torch needs a writable array
        if values.ndim == 1:
            weights = model.metadata_categorical_embedding_layers[idx].weight
            embedding = weights[torch.as_tensor(values, dtype=torch.int64, device=weights.device)]
        else:
            embedding = torch.as_tensor(values, dtype=torch.float32)
        candidate_embeddings.append(embedding.detach().to(device, dtype=torch.float32))
    n_candidates = candidate_embeddings[0].shape[0]
    if any(e.shape[0] != n_candidates for e in candidate_embeddings):
        raise ValueError("all features need the same number of candidates")

    rows_per_data_chunk = max(1, batch_size // n_candidates)
    df = orig_df.copy()
    for feature in dataset_kwargs["model_features"] or []:
        df[feature] = 0  # placeholders, the candidates are injected in the forward call below
    for col in columns_to_keep:
        # copies: the dataset replaces e.g. the sequence column by its encoding
        df[f"_kept_{col}"] = orig_df[col]

    with tempfile.TemporaryDirectory() as fallback_dir:
        file_path = Path(tmp_dir or fallback_dir) / "metadata_candidates_dataset.parquet"
        df.to_parquet(file_path)
        encoded_dataset = ChargeStateDataset(
            data_format="parquet",
            test_data_source=str(file_path),
            sequence_column=seq_column,
            label_column=label_column,
            max_seq_len=dataset_kwargs["max_seq_len"],
            batch_size=rows_per_data_chunk,
            dataset_type=dataset_kwargs["dataset_type"],
            encoding_scheme=dataset_kwargs["encoding_scheme"],
            alphabet=dataset_kwargs["alphabet"],
            model_features=dataset_kwargs["model_features"],
            dataset_columns_to_keep=[f"_kept_{col}" for col in columns_to_keep],
            num_proc=dataset_num_proc(num_proc),
        )
        kept = {col: np.asarray(encoded_dataset["test"][f"_kept_{col}"]) for col in columns_to_keep}

        model.eval()
        logits, labels = [], []
        with torch.no_grad():
            for batch in encoded_dataset.tensor_test_data:
                seq = batch[seq_column].to(device, dtype=torch.long)
                chunk_size = seq.shape[0]
                # repeat the encoded sequences for every candidate (candidate-major), do 1 combined forward call
                provided = {
                    idx: embedding.repeat_interleave(chunk_size, dim=0)
                    for idx, embedding in enumerate(candidate_embeddings)
                }
                # the embeddings are provided, but placeholder tensors are required
                placeholders = [
                    torch.zeros(chunk_size * n_candidates, dtype=torch.int64, device=device) for _ in features
                ]
                charge_prediction = model(
                    src=seq.repeat(n_candidates, 1),
                    list_of_scalar_meta_tensors=None,
                    list_of_categorical_meta_tensors=placeholders,
                    provided_cat_meta_embedding=provided,
                )
                logits.append(charge_prediction.view(n_candidates, chunk_size, -1).transpose(0, 1).cpu())
                labels.append(batch[label_column].to(dtype=torch.float32))

    kept[label_column] = torch.cat(labels)
    return torch.cat(logits), kept


def score_metadata_candidates(
    logits: torch.Tensor,
    label_vectors: torch.Tensor,
    dominant_cs: np.ndarray,
    criterion: torch.nn.Module,
    num_charges: int,
    metrics: Iterable[str] = ("mean_loss", "median_loss", "mcc"),
    to_probabilities: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> pd.DataFrame:
    """Loss, MCC & (CSD models) RPS macro of every metadata candidate on labelled peptides.

    Args:
        logits (torch.Tensor): predictions, shape (n_sequences, n_candidates, num_charges), see
            predict_metadata_candidates().
        label_vectors (torch.Tensor): label vectors, shape (n_sequences, num_charges).
        dominant_cs (np.ndarray): true dominant CS (1-based), shape (n_sequences,).
        criterion (torch.nn.Module): loss w/ reduction="none" (see default_criterion()).
        num_charges (int): number of charge states (classes).
        metrics (Iterable[str], optional): which of "mean_loss", "median_loss", "mcc" & "rps_macro" to compute (the
            MCC is the slowest). "rps_macro" (CSD models): 1/2 * (mean RPS of the single-CS + mean RPS of the multi-CS
            peptides), the early stopping score of the training (training_utils.csd_monitor_score(); a CS category
            w/o peptides is left out). Defaults to ("mean_loss", "median_loss", "mcc").
        to_probabilities (Callable, optional): logits -> probability vectors (along the last dim), the output
            normalization of the model (model.to_probabilities()), needed for "rps_macro". Defaults to None.

    Returns:
        pd.DataFrame: 1 row per candidate (in candidate order), 1 column per metric

    Author: Ayla Schröder
    """
    n_seq, n_candidates, _ = logits.shape
    metrics = list(metrics)
    scores = {}
    if "mean_loss" in metrics or "median_loss" in metrics:
        loss = calc_loss(
            logits.reshape(n_seq * n_candidates, -1),
            label_vectors.to(logits.dtype).repeat_interleave(n_candidates, dim=0),
            criterion,
        )
        # pandas mean/median per candidate, 1 column per candidate
        loss = pd.DataFrame(loss.view(n_seq, n_candidates).numpy())
        if "mean_loss" in metrics:
            scores["mean_loss"] = loss.mean(axis=0).values
        if "median_loss" in metrics:
            scores["median_loss"] = loss.median(axis=0).values
    if "mcc" in metrics:
        predicted_cs = torch.argmax(logits, dim=2) + 1  # (n_seq, n_candidates), 1-based
        scores["mcc"] = [dominant_cs_mcc(predicted_cs[:, c], dominant_cs, num_charges) for c in range(n_candidates)]
    if "rps_macro" in metrics:
        if to_probabilities is None:
            raise ValueError("rps_macro needs to_probabilities (the output normalization of the model)")
        labels = label_vectors.to(logits.dtype)
        with torch.no_grad():
            rps = ranked_probability_score(to_probabilities(logits), labels.unsqueeze(1))  # (n_seq, n_candidates)
        is_multi = (number_diff_cs_of(labels) > 1).numpy()
        means = {
            f"rps_{cat}": (
                rps[torch.from_numpy(mask)].mean(dim=0).numpy() if mask.any() else np.full(n_candidates, np.nan)
            )
            for cat, mask in (("single_cs", ~is_multi), ("multi_cs", is_multi))
        }
        scores["rps_macro"] = [
            csd_monitor_score({key: float(values[c]) for key, values in means.items()}) for c in range(n_candidates)
        ]
    return pd.DataFrame(scores)


def select_best_candidate(scores: pd.DataFrame, selection_metric: str = "mean_loss") -> int:
    """Position (row label) of the best candidate in a score table (see score_metadata_candidates()).

    Args:
        scores (pd.DataFrame): 1 row per candidate.
        selection_metric (str, optional): "mean_loss" (lowest; continuous, less noisy), "rps_macro" (lowest; CSD
            models, see score_metadata_candidates()) or "mcc" (highest). Defaults to "mean_loss". Ties: the first row.

    Returns:
        int: row label of the best candidate

    Author: Ayla Schröder
    """
    if selection_metric not in SELECTION_METRICS:
        raise ValueError(f"selection_metric must be one of {SELECTION_METRICS}, not {selection_metric}")
    return scores["mcc"].idxmax() if selection_metric == "mcc" else scores[selection_metric].idxmin()


def metadata_candidate_table(
    model: torch.nn.Module, config: dict, kinds: Sequence[str] = ("level0", "project", "raw_file")
) -> tuple[pd.DataFrame, dict]:
    """All metadata candidates of a model w/ PID and/or RID, e.g. to predict holdout peptides once w/ every candidate
    (predict_metadata_candidates()) & calibrate on these predictions (select_calibration_levels()).

    Candidate kinds:
        level0    1 candidate: the mean of all learned embeddings of every feature (no information)
        project   1 per known project: its PID & (model w/ RID) the mean RID embedding of its raw files
        raw_file  1 per known raw file: its RID & (model w/ PID) the PID of its project (only for a model w/ RID)

    Args:
        model (torch.nn.Module): trained model.
        config (dict): parsed model config.
        kinds (Sequence[str], optional): candidate kinds to include, in this order. Defaults to all 3.

    Returns:
        tuple[pd.DataFrame, dict]: 1 row per candidate (kind, pid, PXD_id, rid; -1 / "mean" where not applicable) &
            {feature: candidate embeddings, shape (n_candidates, embedding dim)} for predict_metadata_candidates()

    Author: Ayla Schröder
    """
    features = _categorical_features(config)
    has_rid = RID_FEATURE in features
    pid_map = load_known_pid_map(config)
    projects = pd.DataFrame({"PXD_id": list(pid_map), "pid": list(pid_map.values())}).sort_values("pid")
    rows = {
        "level0": pd.DataFrame({"kind": ["level0"], "pid": [-1], "PXD_id": ["mean"], "rid": [-1]}),
        "project": projects.assign(kind="project", rid=-1),
    }
    if has_rid:
        known = load_known_rid_map(config)
        if set(known[PID_FEATURE]) != set(projects.pid):
            raise ValueError("the known raw files & the known projects don't match")
        rows["raw_file"] = known.rename(columns={PID_FEATURE: "pid", RID_FEATURE: "rid"})[
            ["PXD_id", "pid", "rid"]
        ].assign(kind="raw_file")
    elif "raw_file" in kinds:
        kinds = [k for k in kinds if k != "raw_file"]  # a model w/o RID has no raw file candidates
    table = pd.concat([rows[k] for k in kinds], ignore_index=True)[["kind", "pid", "PXD_id", "rid"]]

    embeddings = {}
    for idx, feature in enumerate(features):
        weights = get_categorical_embedding_weights(model, idx)
        if feature == PID_FEATURE:
            emb = weights[table.pid.clip(lower=0).values]
        else:
            emb = weights[table.rid.clip(lower=0).values]
            is_project = (table.kind == "project").values
            if is_project.any():
                project_means = project_mean_rid_embeddings(model, config, load_known_rid_map(config))
                emb[is_project] = np.stack([project_means[p] for p in table.pid[is_project]])
        emb[(table.kind == "level0").values] = compute_mean_categorical_embedding(model, idx)
        embeddings[feature] = emb
    return table, embeddings


def select_calibration_levels(
    logits: torch.Tensor,
    label_vectors: torch.Tensor,
    dominant_cs: np.ndarray,
    candidate_table: pd.DataFrame,
    is_calibration: np.ndarray,
    criterion: torch.nn.Module,
    num_charges: int,
    selection_metric: str = "mean_loss",
    to_probabilities: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict:
    """Chosen metadata candidate per calibration level for 1 dataset (e.g. 1 raw file), from the predictions of its
    peptides w/ every candidate (see metadata_candidate_table() & predict_metadata_candidates()).

    Levels (only those whose candidate kinds are in candidate_table):
        L0   no calibration: the level0 candidate (mean embeddings)
        L1a  PID calibration: the best project on the calibration peptides
        L1b  + RID calibration: the best raw file of the project chosen in L1a on the calibration peptides (w/o raw
             file candidates: = L1a)
        L2   best candidate on all peptides (calibration + non-calibration peptides): the best raw file (w/o raw file
             candidates: the best project) - upper bound of the calibration

    Args:
        logits (torch.Tensor): predictions of the dataset's peptides, shape (n_peptides, n_candidates, num_charges)
        label_vectors (torch.Tensor): labels, shape (n_peptides, num_charges)
        dominant_cs (np.ndarray): true dominant CS (1-based), shape (n_peptides,)
        candidate_table (pd.DataFrame): 1 row per candidate (columns kind & pid), see metadata_candidate_table()
        is_calibration (np.ndarray): boolean mask of the calibration peptides, shape (n_peptides,)
        criterion (torch.nn.Module): loss w/ reduction="none" (see default_criterion())
        num_charges (int): number of charge states
        selection_metric (str, optional): see select_best_candidate(); for CSD models as in pid_calibration():
            default_selection_metric(config) ("rps_macro"). Defaults to "mean_loss".
        to_probabilities (Callable, optional): the output normalization of the model (model.to_probabilities()),
            needed for "rps_macro", see score_metadata_candidates(). Defaults to None.

    Returns:
        dict: {level: position of the chosen candidate in candidate_table}

    Author: Ayla Schröder
    """
    masks = {
        "calib": torch.as_tensor(np.asarray(is_calibration, dtype=bool)),
        "all": torch.ones(len(dominant_cs), dtype=torch.bool),
    }
    if selection_metric not in SELECTION_METRICS:
        raise ValueError(f"selection_metric must be one of {SELECTION_METRICS}, not {selection_metric}")
    metrics = (selection_metric,)

    def best(part: str, candidates: np.ndarray) -> int:
        """position of the best of the candidates on the calibration ("calib") or all ("all") peptides"""
        mask = masks[part]
        scores = score_metadata_candidates(
            logits[mask][:, candidates],
            label_vectors[mask],
            np.asarray(dominant_cs)[mask.numpy()],
            criterion,
            num_charges,
            metrics=metrics,
            to_probabilities=to_probabilities,
        ).set_index(pd.Index(candidates))
        return int(select_best_candidate(scores, selection_metric))

    is_kind = {kind: np.flatnonzero(candidate_table.kind.values == kind) for kind in candidate_table.kind.unique()}
    chosen = {}
    if "level0" in is_kind:
        chosen["L0"] = int(is_kind["level0"][0])
    if "project" in is_kind:
        chosen["L1a"] = best("calib", is_kind["project"])
        if "raw_file" in is_kind:
            raw_files = is_kind["raw_file"]
            same_project = raw_files[candidate_table.pid.values[raw_files] == candidate_table.pid.iloc[chosen["L1a"]]]
            chosen["L1b"] = best("calib", same_project)
        else:
            chosen["L1b"] = chosen["L1a"]
    finest = "raw_file" if "raw_file" in is_kind else "project"
    if finest in is_kind:
        chosen["L2"] = best("all", is_kind[finest])
    return chosen


def _calibrate(
    model: torch.nn.Module,
    config: dict,
    outdir: Path,
    orig_df: pd.DataFrame,
    candidates: dict,
    candidate_table: pd.DataFrame,
    file_stems: tuple[str, str],
    n_calibration_peptides: int,
    calibration_peptide_selection: str,
    random_state: int,
    calibration_batch_size: int,
    save_intermediates: bool,
    criterion: torch.nn.Module | None,
    selection_metric: str | None,
    num_proc: int | None = None,
) -> pd.DataFrame:
    """Shared part of pid_calibration() & rid_calibration(): calibration peptides -> scores of every candidate.

    Returns the score table: candidate_table (1 row per candidate, sorted like the candidates) + the dataset
    identity, mean_loss, median_loss, mcc, (CSD models) rps_macro & a boolean column "best" (the selected candidate).

    Author: Ayla Schröder
    """
    orig_dataset_name = orig_df.PXD_id.iloc[0]

    # truncated peptides would falsify the calibration
    orig_df, _ = split_off_too_long_peptides(orig_df, config)
    if len(orig_df) == 0:
        raise ValueError(
            f"{orig_dataset_name}: all peptides are longer than the {max_residues_from_config(config)} residues "
            "the model can predict - no calibration possible"
        )
    calibration_df = select_calibration_peptides(
        orig_df, n_calibration_peptides, calibration_peptide_selection, random_state
    )
    if len(orig_df) < n_calibration_peptides:
        print(f"dataframe has less than {n_calibration_peptides} peptides: ", len(orig_df))

    calibr_data_dir = Path(outdir) / "calibration_data"
    calibr_data_dir.mkdir(parents=True, exist_ok=True)
    kept_columns = ["PXD_id", PID_FEATURE, RID_FEATURE, "modified_sequence", "dominant_cs"]
    # the original identities of the dataset, the model only gets the candidates
    calibration_df = calibration_df.rename(columns={c: f"orig_{c}" for c in kept_columns[:3]})
    logits, kept = predict_metadata_candidates(
        model,
        config,
        calibration_df,
        candidates,
        batch_size=calibration_batch_size,
        tmp_dir=calibr_data_dir,
        columns_to_keep=[f"orig_{c}" for c in kept_columns[:3]] + kept_columns[3:],
        num_proc=num_proc,
    )
    label_column = dataset_kwargs_from_config(config)["label_column"]
    criterion = criterion if criterion is not None else default_criterion(config)
    selection_metric = selection_metric or default_selection_metric(config)
    is_csd = config["model"]["model_flavour"] == "relative"
    scores = score_metadata_candidates(
        logits,
        kept[label_column],
        kept["dominant_cs"],
        criterion,
        config["model"]["num_charges"],
        metrics=("mean_loss", "median_loss", "mcc")
        + (("rps_macro",) if is_csd or selection_metric == "rps_macro" else ()),
        to_probabilities=model.to_probabilities,
    )
    scores = pd.concat([candidate_table.reset_index(drop=True), scores], axis=1)
    for c in kept_columns[:3]:
        scores[f"orig_{c}"] = kept[f"orig_{c}"][0]
    scores["best"] = False
    scores.loc[select_best_candidate(scores, selection_metric), "best"] = True

    if save_intermediates:
        # per (sequence, candidate) debug table, candidate-major like the forward calls
        n_seq, n_candidates, _ = logits.shape
        per_seq = candidate_table.loc[candidate_table.index.repeat(n_seq)].reset_index(drop=True)
        for col in [f"orig_{c}" for c in kept_columns[:3]] + kept_columns[3:]:
            per_seq[col] = np.tile(kept[col], n_candidates)
        per_seq["predicted_dom_cs"] = torch.argmax(logits, dim=2).T.reshape(-1).numpy() + 1
        per_seq["loss"] = calc_loss(
            logits.transpose(0, 1).reshape(n_seq * n_candidates, -1),
            kept[label_column].repeat(n_candidates, 1),
            criterion,
        ).numpy()
        per_seq["predicted_vector_logits"] = list(logits.transpose(0, 1).reshape(n_seq * n_candidates, -1).numpy())
        per_seq.to_parquet(calibr_data_dir / f"{file_stems[0]}.parquet", index=False)
        scores.to_parquet(calibr_data_dir / f"{file_stems[1]}.parquet", index=False)
    return scores


def pid_calibration(
    model: torch.nn.Module,
    config: dict,
    outdir: Path,
    orig_df: pd.DataFrame,
    pids_known_to_model_map: dict,
    mean_rid_embedding: np.ndarray | dict | None,
    random_state: int = 42,
    calibration_batch_size: int = 8192,
    save_intermediates: bool = False,
    criterion: torch.nn.Module | None = None,
    n_calibration_peptides: int = 500,
    calibration_peptide_selection: str = "random",
    selection_metric: str | None = None,
    return_scores: bool = False,
    num_proc: int | None = None,
) -> tuple[int, str] | tuple[int, str, pd.DataFrame]:
    """Calibrate the best-matching PID (project) for a dataset whose true PXD_id is unknown to the model.

    Runs a sample of up to n_calibration_peptides peptides from orig_df through the model once per PID known to
    the model (for a model w/ RID: holding RID fixed at a RID embedding, since the true raw file is unknown too),
    and returns the PID whose predictions best match the true labels: by default (default_selection_metric()) the
    lowest RPS macro for CSD (relative) models (the early stopping score of the training) & the lowest mean loss
    (the training loss, e.g. cross entropy) otherwise.

    Args:
        model (torch.nn.Module): trained PrecursorChargeStateTransformerEncoder (see load_model()).
        config (dict): parsed model config (see load_n_parse_config()); used for dataset/model
            hyperparameters (sequence_column, label_column, model_features, max_seq_len, alphabet,
            encoding_scheme, dataset_type, num_charges).
        outdir (Path): directory to write calibration intermediates & results to.
        orig_df (pd.DataFrame): peptide sequences & labels for a single (PXD_id, raw_file_int_categ) holdout group;
            must contain PXD_id, PXD_id_int_categ, raw_file_int_categ, modified_sequence, dominant_cs.
        pids_known_to_model_map (dict): {PXD_id: PXD_id_int_categ} of PIDs known to the model, e.g.
            from load_known_pid_map(). One candidate is scored per entry.
        mean_rid_embedding (np.ndarray | dict | None): RID embedding as stand-in for the unknown raw file: 1
            embedding for all candidates, e.g. the mean of all learned RID embeddings from
            compute_mean_categorical_embedding(), or {PXD_id_int_categ: embedding} w/ 1 embedding per candidate
            PID, e.g. the mean RID embedding of the project's raw files from project_mean_rid_embeddings().
            None for a model w/o RID (only PID as metadata). A model w/ RID but w/o PID needs the dict: then the
            projects are represented by their RID embedding only.
        random_state (int, optional): random state for peptide subsampling. Defaults to 42.
        calibration_batch_size (int, optional): target number of (sequence, candidate-PID) rows per
            forward call. Internally split into `max(1, calibration_batch_size // num_candidates)`
            sequences per encoded-data chunk, each chunk combined with every candidate PID in one
            forward call - so actual forward-call size is
            `(calibration_batch_size // num_candidates) * num_candidates`, close to but not always
            exactly calibration_batch_size. Defaults to 8192 (forward-only, so well above the
            training batch size; back off on OOM).
        save_intermediates (bool, optional): whether to write the per-sequence
            (pid_calibr_pept_preds.parquet) and per-candidate-PID (pid_calibr_preds_avg.parquet)
            debug tables to outdir / "calibration_data". Neither is needed to compute the returned best PID -
            only enable this for debugging/inspecting individual candidates. Defaults to False.
        criterion (torch.nn.Module, optional): loss with reduction="none", for the per-candidate loss (used for
            the selection by default, except for CSD models). Defaults to None: built from the config's loss section,
            like during training.
        n_calibration_peptides (int, optional): see select_calibration_peptides(). Defaults to 500.
        calibration_peptide_selection (str, optional): see select_calibration_peptides(). Defaults to "random".
        selection_metric (str, optional): "mean_loss", "rps_macro" or "mcc", see select_best_candidate(). Defaults
            to None: default_selection_metric() - "rps_macro" for CSD (relative) models, "mean_loss" otherwise.
        return_scores (bool, optional): additionally return the score table of all candidates. Defaults to False.
        num_proc (int, optional): worker processes for encoding the dataset (dlomix `num_proc`). Defaults to
            None: the CPUs this process may run on (see inference_utils.dataset_num_proc()).

    Returns:
        tuple[int, str]: (best_pid, best_pxd_id) - the PXD_id_int_categ / PXD_id combination that
            achieved the best score; w/ return_scores additionally the score table (1 row per candidate PID:
            inference_pxd_id, inference_pid, mean_loss, median_loss, mcc, (CSD models) rps_macro, best).

    Author: Ayla Schröder
    """
    features = _categorical_features(config)
    has_pid, has_rid = PID_FEATURE in features, RID_FEATURE in features
    if has_rid and mean_rid_embedding is None:
        raise ValueError("mean_rid_embedding is needed for a model w/ RID & must be None for a model w/o RID")
    if not has_rid and mean_rid_embedding is not None:
        raise ValueError("mean_rid_embedding is needed for a model w/ RID & must be None for a model w/o RID")
    if not has_pid and not isinstance(mean_rid_embedding, dict):
        raise ValueError("a model w/o PID needs 1 RID embedding per candidate project (dict) for the PID calibration")

    candidate_table = pd.DataFrame(
        {
            "inference_pxd_id": list(pids_known_to_model_map.keys()),
            "inference_pid": list(pids_known_to_model_map.values()),
        }
    ).sort_values("inference_pid", kind="stable")
    candidates = {}
    if has_pid:
        candidates[PID_FEATURE] = candidate_table.inference_pid.values
    if has_rid:
        if isinstance(mean_rid_embedding, dict):
            candidates[RID_FEATURE] = np.stack([mean_rid_embedding[pid] for pid in candidate_table.inference_pid])
        else:
            candidates[RID_FEATURE] = np.tile(np.asarray(mean_rid_embedding), (len(candidate_table), 1))

    scores = _calibrate(
        model,
        config,
        outdir,
        orig_df,
        candidates,
        candidate_table,
        ("pid_calibr_pept_preds", "pid_calibr_preds_avg"),
        n_calibration_peptides,
        calibration_peptide_selection,
        random_state,
        calibration_batch_size,
        save_intermediates,
        criterion,
        selection_metric,
        num_proc=num_proc,
    )
    best_row = scores[scores.best].iloc[0]
    best = (best_row["inference_pid"], best_row["inference_pxd_id"])
    return (*best, scores) if return_scores else best


def rid_calibration(
    model: torch.nn.Module,
    config: dict,
    outdir: Path,
    orig_df: pd.DataFrame,
    candidate_rids: Iterable[int],
    pid: int | None = None,
    random_state: int = 42,
    calibration_batch_size: int = 8192,
    save_intermediates: bool = False,
    criterion: torch.nn.Module | None = None,
    n_calibration_peptides: int = 500,
    calibration_peptide_selection: str = "random",
    selection_metric: str | None = None,
    return_scores: bool = False,
    num_proc: int | None = None,
) -> int | tuple[int, pd.DataFrame]:
    """Calibrate the best-matching RID (raw file known to the model) for a dataset whose raw file is unknown.

    Like pid_calibration(), but the candidates are known RIDs, e.g. the raw files of the project chosen by
    pid_calibration() (see load_known_rid_map()). A model w/ PID keeps the PID fixed at `pid`.

    Args:
        model, config, outdir, orig_df, random_state, calibration_batch_size, criterion, n_calibration_peptides,
            calibration_peptide_selection, selection_metric: see pid_calibration(). Use the same calibration
            peptides (n_calibration_peptides, calibration_peptide_selection, random_state) as for the PID
            calibration.
        candidate_rids (Iterable[int]): raw_file_int_categ of the candidates.
        pid (int, optional): PXD_id_int_categ used w/ every candidate (the calibrated PID), needed for a model w/
            PID & must be None for a model w/o PID. Defaults to None.
        save_intermediates (bool, optional): write the debug tables rid_calibr_pept_preds.parquet &
            rid_calibr_preds_avg.parquet, see pid_calibration(). Defaults to False.
        return_scores (bool, optional): additionally return the score table of all candidates (1 row per
            candidate RID: inference_pid, inference_rid, mean_loss, median_loss, mcc, (CSD models) rps_macro,
            best). Defaults to False.
        num_proc (int, optional): worker processes for encoding the dataset (dlomix `num_proc`). Defaults to
            None: the CPUs this process may run on (see inference_utils.dataset_num_proc()).

    Returns:
        int: the best raw_file_int_categ (w/ return_scores additionally the score table)

    Author: Ayla Schröder
    """
    features = _categorical_features(config)
    if RID_FEATURE not in features:
        raise ValueError("RID calibration needs a model w/ RID")
    if (PID_FEATURE in features) != (pid is not None):
        raise ValueError("pid is needed for a model w/ PID & must be None for a model w/o PID")

    candidate_table = pd.DataFrame({"inference_rid": np.asarray(list(candidate_rids), dtype=np.int64)})
    if len(candidate_table) == 0:
        raise ValueError("no candidate RIDs")
    candidate_table.insert(0, "inference_pid", pid)
    candidates = {RID_FEATURE: candidate_table.inference_rid.values}
    if pid is not None:
        candidates[PID_FEATURE] = np.full(len(candidate_table), int(pid))

    scores = _calibrate(
        model,
        config,
        outdir,
        orig_df,
        candidates,
        candidate_table,
        ("rid_calibr_pept_preds", "rid_calibr_preds_avg"),
        n_calibration_peptides,
        calibration_peptide_selection,
        random_state,
        calibration_batch_size,
        save_intermediates,
        criterion,
        selection_metric,
        num_proc=num_proc,
    )
    best_rid = int(scores.loc[scores.best, "inference_rid"].iloc[0])
    return (best_rid, scores) if return_scores else best_rid


def load_known_pid_map(config: dict) -> dict:
    """Load the {PXD_id: PXD_id_int_categ} mapping of the projects (PIDs) the model was trained on.

    Only the integer PIDs (rows of the PID embedding that were actually trained) are needed for
    the PID calibration; the PXD_ids are for reporting. Source, in this order:
    1. `known_pids.csv` in the model's output dir (config["general"]["output_dir"]), written by
       train_pcs_transformer.py (see training_utils.save_known_pids());
    2. the fallback shipped with this repo, `resources/known_pids_combi40.csv`: the projects of the combi40
       training data (groundtruth_data_choices_Nov26), for models w/o known_pids.csv.

    For a model w/o PID (e.g. RID only), the projects of the known raw files are returned instead (see
    load_known_rid_map()).

    Args:
        config (dict): parsed model config (see load_n_parse_config()).

    Returns:
        dict: {PXD_id: PXD_id_int_categ}

    Author: Ayla Schröder
    """
    model_features = config["shared_of_data_n_training"]["model_features"]
    if PID_FEATURE not in model_features:
        known = load_known_rid_map(config)[["PXD_id", PID_FEATURE]].drop_duplicates().sort_values(PID_FEATURE)
        return pd.Series(known[PID_FEATURE].values, index=known["PXD_id"]).to_dict()

    model_dir_csv = Path(config["general"].get("output_dir", "")) / KNOWN_PIDS_FILENAME
    if model_dir_csv.is_file():
        csv_path = model_dir_csv
    else:
        csv_path = FALLBACK_KNOWN_PIDS_CSV
    print(f"known PIDs read from: {csv_path}")

    known = pd.read_csv(csv_path)
    pid_map = pd.Series(known["PXD_id_int_categ"].values, index=known["PXD_id"]).to_dict()

    pid_index = model_features.index("PXD_id_int_categ")
    nr_pid_categories = config["model"]["categorical_meta_feat_nr_cat"][pid_index]
    if max(pid_map.values()) >= nr_pid_categories:
        raise ValueError(
            f"""known PIDs in {csv_path} contain PID {max(pid_map.values())},
            but the model only has {nr_pid_categories} PID embeddings"""
        )
    return pid_map


def load_known_rid_map(config: dict) -> pd.DataFrame:
    """Load the raw files (RIDs) the model was trained on, w/ their project.

    Source, in this order:
    1. `known_rids.csv` in the model's output dir (config["general"]["output_dir"]), written by
       train_pcs_transformer.py (see training_utils.save_known_rids());
    2. the fallback shipped with this repo, `resources/known_rids_combi40.csv`: the raw files of the combi40
       training data (groundtruth_data_choices_Nov26, one_seq_per_raw), for models w/o known_rids.csv.

    Args:
        config (dict): parsed model config (see load_n_parse_config()) of a model w/ RID.

    Returns:
        pd.DataFrame: 1 row per known RID, sorted by RID: PXD_id, PXD_id_int_categ, raw_file, raw_file_int_categ

    Author: Ayla Schröder
    """
    model_features = config["shared_of_data_n_training"]["model_features"]
    if RID_FEATURE not in model_features:
        raise ValueError("the model doesn't use RID as metadata")

    model_dir_csv = Path(config["general"].get("output_dir", "")) / KNOWN_RIDS_FILENAME
    csv_path = model_dir_csv if model_dir_csv.is_file() else FALLBACK_KNOWN_RIDS_CSV
    print(f"known RIDs read from: {csv_path}")
    known = pd.read_csv(csv_path)

    if known[RID_FEATURE].duplicated().any():
        raise ValueError("a known RID belongs to several projects / raw files")
    nr_rid_categories = config["model"]["categorical_meta_feat_nr_cat"][model_features.index(RID_FEATURE)]
    if known[RID_FEATURE].max() >= nr_rid_categories:
        raise ValueError(
            f"known RIDs in {csv_path} contain RID {known[RID_FEATURE].max()}, "
            f"but the model only has {nr_rid_categories} RID embeddings"
        )
    return known.sort_values(RID_FEATURE).reset_index(drop=True)


def project_mean_rid_embeddings(model: torch.nn.Module, config: dict, known_rid_map: pd.DataFrame) -> dict:
    """Per known project, the mean of the learned RID embeddings of its raw files.

    Stand-in for an unknown raw file of a known project, e.g. during the PID calibration (see pid_calibration()).

    Args:
        model (torch.nn.Module): trained model w/ RID.
        config (dict): parsed model config.
        known_rid_map (pd.DataFrame): known RIDs w/ their project, see load_known_rid_map().

    Returns:
        dict: {PXD_id_int_categ: mean RID embedding (np.ndarray)}

    Author: Ayla Schröder
    """
    rid_index = _categorical_features(config).index(RID_FEATURE)
    return {
        int(pid): compute_mean_categorical_embedding(model, rid_index, categories=rids[RID_FEATURE].values)
        for pid, rids in known_rid_map.groupby(PID_FEATURE)
    }
