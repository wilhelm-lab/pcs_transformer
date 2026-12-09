"""Pytorch model training functionalities

Author: Ayla Schröder
"""

import copy
import inspect
import json
import os
import random
from pathlib import Path
from typing import Iterable, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from dlomix.data import load_processed_dataset
from dlomix.data.charge_state import ChargeStateDataset
from torchinfo import summary
from torchview import draw_graph

from .evaluation_utils import (
    apply_eval_metrics_mean_across_seq,
    dominant_cs_mcc,
    eval_metric_means,
    within_peptide_agreement,
)
from .loss_utils import calc_loss, calc_mean_loss

DEFAULT_SEED = 42


def set_seed(seed: int) -> None:
    """Seed all random number generators used during training (weight init., shuffling, dropout, ...).

    Args:
        seed (int): seed value, logged in config_updated.yaml

    Author: Ayla Schröder
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic CUBLAS operations
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds all GPUs
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # seeding alone isn't enough on GPU: runs differed w/ torch 2.11; raises an error for ops w/o deterministic version
    torch.use_deterministic_algorithms(True)


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch, resume_state: dict | None = None):
    """save training checkpoint
    Args:
        path (Path): path to save the checkpoint
        model: model to save
        optimizer: optimizer to save
        scheduler: scheduler to save
        epoch: current epoch number
        resume_state (dict, optional): further training state needed to resume the training exactly (early stopper,
            LR warmup, training step count & the eval metrics of the epochs so far, see restore_training_state()).
            Defaults to None (not saved).
    """
    torch.save(
        {
            "epoch": epoch,
            "resume_state": resume_state,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler else None,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        },
        path,
    )


def load_checkpoint(path: Path, model, optimizer, scheduler):
    """load training checkpoint
    Args:
        path (Path): path to load the checkpoint from
        model: initialized model to load the state into
        optimizer: initialized optimizer to load the state into
        scheduler: initialized scheduler to load the state into

    Returns:
        epoch: epoch to resume from
    """
    # weights_only=False, cause the checkpoint also contains the RNG states (see save_checkpoint)
    # - only load files you trust
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])

    if ckpt["scheduler_state"] and scheduler:
        scheduler.load_state_dict(ckpt["scheduler_state"])

    epoch = ckpt["epoch"]
    torch.set_rng_state(ckpt["torch_rng"])
    if torch.cuda.is_available() and ckpt["cuda_rng"]:
        torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
    np.random.set_state(ckpt["numpy_rng"])
    random.setstate(ckpt["python_rng"])

    return epoch


class EarlyStopper:
    """Early stopping class to stop training if a validation metric does not improve for a certain number of epochs

    adjusted from https://stackoverflow.com/a/73704579

    Author:
        Ayla Schröder
    """

    def __init__(self, patience: int = 1, min_delta: float = 0, mode: str = "min"):
        """
        Args:
            patience (int): number of epochs with no improvement after which training will be stopped
            min_delta (float): minimum relative improvement of the validation metric to count as improvement & reset
                the patience, e.g. 0.01 = 1 %. Relative, cause the scale of the loss differs a lot between loss
                functions.
            mode (str): "min" if lower values are better (e.g. a loss), "max" if higher values are better (e.g. MCC)
        """
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', not {mode}")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.epochs_wo_improvement = 0
        self.best_value = None
        self.value_at_last_improvement = None
        self.best_model_state = None

    def _better(self, value: float, reference: float | None, min_delta: float = 0) -> bool:
        """whether value is better than reference by at least the relative min_delta (always True w/o reference)"""
        if reference is None:
            return True
        if self.mode == "min":
            return value < reference - min_delta * abs(reference)
        return value > reference + min_delta * abs(reference)

    def state_dict(self) -> dict:
        """state of the early stopper w/o the best model state (that is in checkpoint_best_model.pt)"""
        return {
            "best_value": self.best_value,
            "value_at_last_improvement": self.value_at_last_improvement,
            "epochs_wo_improvement": self.epochs_wo_improvement,
        }

    def load_state_dict(self, state: dict):
        """restore the state of state_dict()"""
        self.best_value = state["best_value"]
        self.value_at_last_improvement = state["value_at_last_improvement"]
        self.epochs_wo_improvement = state["epochs_wo_improvement"]

    def update(self, validation_metric: float) -> tuple[bool, bool]:
        """update the state w/ the validation metric of 1 epoch (see early_stop())

        Returns:
            tuple[bool, bool]: (new best value, training should be stopped)
        """
        is_best = self._better(validation_metric, self.best_value)
        if is_best:
            self.best_value = validation_metric
        if self._better(validation_metric, self.value_at_last_improvement, self.min_delta):
            self.value_at_last_improvement = validation_metric
            self.epochs_wo_improvement = 0
            return is_best, False
        self.epochs_wo_improvement += 1
        return is_best, self.epochs_wo_improvement >= self.patience

    def early_stop(self, validation_metric, model, optimizer, scheduler, epoch, path: Path) -> bool:
        """Check if the validation metric has improved and update the model state accordingly

        The best model state is kept for any new best value. The patience is only reset, if the metric is at least
        min_delta better than its value at the last reset, so a slow crawl still resets once its improvements add up to
        min_delta.

        Args:
            validation_metric (float): current value of the monitored validation metric
            model (torch.nn.Module): model to be saved if the validation metric improves

        Returns:
            bool: True if training should be stopped, False otherwise
        """

        is_best, stop = self.update(validation_metric)
        if is_best:
            # state_dict() only holds references to the live weights, a copy is needed to keep the current states w/o
            # them being updated
            self.best_model_state = copy.deepcopy(model.state_dict())
            # save best model state
            save_checkpoint(
                path=path / "checkpoint_best_model.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
            )
        return stop


def restore_training_state(
    output_dir: Path,
    model,
    optimizer,
    scheduler,
    warmup,
    early_stopper: EarlyStopper,
    steps_per_epoch: int,
    monitored_metric: str,
    history: list[dict] | None = None,
    validate_fn=None,
) -> tuple[int, list[dict], int]:
    """Resume a training from output_dir/checkpoint.pt (rolling checkpoint of the last finished epoch): restores model,
    optimizer, LR scheduler & RNG states, the LR warmup, the early stopper (incl. the best model state of
    checkpoint_best_model.pt) & the eval metrics of the finished epochs.

    Checkpoints w/ a resume_state (see save_checkpoint()) are restored exactly. Older checkpoints w/o it:
    - early stopper & eval metrics: replayed from history (the per-epoch eval metrics, e.g. from W&B), if it covers
      every finished epoch; otherwise approximated: best value = validate_fn() on the best model state, patience counter
      = epochs since the best epoch, the next patience reset needs min_delta improvement over the best value (slightly
      stricter than w/o crash, if the best epoch didn't reset the patience); eval metrics of the finished epochs: empty.
    - LR warmup: steps done = finished epochs x steps_per_epoch; training step count: unknown, 0.

    Args:
        output_dir (Path): output dir of the training to resume
        model, optimizer, scheduler: initialized, as at the start of the training
        warmup (LinearWarmup | None): initialized LR warmup
        early_stopper (EarlyStopper): initialized early stopper
        steps_per_epoch (int): number of training batches per epoch
        monitored_metric (str): key of the metric monitored by the early stopper
        history (list[dict], optional): per-epoch eval metrics (key "epoch") of the training so far. Defaults to None.
        validate_fn (callable, optional): returns the monitored metric of the current model state (fallback w/o
            history). Defaults to None.

    Returns:
        tuple[int, list[dict], int]: epoch to start from, eval metrics of the finished epochs, training step count

    Author: Ayla Schröder
    """
    output_dir = Path(output_dir)
    epoch = load_checkpoint(output_dir / "checkpoint.pt", model, optimizer, scheduler)
    resume_state = torch.load(output_dir / "checkpoint.pt", map_location="cpu", weights_only=False).get("resume_state")
    best_path = output_dir / "checkpoint_best_model.pt"
    best = torch.load(best_path, map_location="cpu", weights_only=False) if best_path.exists() else None
    if best is not None:
        early_stopper.best_model_state = best["model_state"]

    if resume_state is not None:  # exact
        early_stopper.load_state_dict(resume_state["early_stopper"])
        if warmup is not None:
            warmup.steps_done = resume_state["warmup_steps_done"]
        print(f"resumed after epoch {epoch} (exact training state)")
        return epoch + 1, list(resume_state["eval_metrics"]), resume_state["train_step_count"]

    if warmup is not None:
        warmup.steps_done = min((epoch + 1) * steps_per_epoch, warmup.warmup_steps)
        if warmup.active:  # else the LR of the optimizer state (incl. LR scheduler reductions) is kept
            warmup._set_lr()

    by_epoch = {int(row["epoch"]): row for row in (history or []) if row.get("epoch") is not None}
    if all(e in by_epoch and by_epoch[e].get(monitored_metric) is not None for e in range(epoch + 1)):
        eval_metrics = [dict(by_epoch[e]) for e in range(epoch + 1)]
        for row in eval_metrics:
            early_stopper.update(row[monitored_metric])
        print(f"resumed after epoch {epoch}: early stopper replayed from the eval metrics history")
        return epoch + 1, eval_metrics, 0

    if best is None or validate_fn is None:
        raise ValueError("no complete eval metrics history & no best model checkpoint / validate_fn to resume from")
    current_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best["model_state"])
    best_value = validate_fn()
    model.load_state_dict(current_state)
    early_stopper.load_state_dict(
        {
            "best_value": best_value,
            "value_at_last_improvement": best_value,
            "epochs_wo_improvement": epoch - best["epoch"],
        }
    )
    print(
        f"resumed after epoch {epoch} w/o eval metrics history: early stopper approximated (best epoch {best['epoch']},"
        f" {monitored_metric} = {best_value:.6g}, {epoch - best['epoch']} epochs w/o improvement)"
    )
    return epoch + 1, [], 0


def metadata_tensor_collector(
    batch: torch.Tensor, feature_name_list: Iterable, device: torch.device
) -> Tuple[Iterable, Iterable]:
    """Collect metadata vectors from the batch and differentiate between scalar and categorical (k-hot) metadata.

    Since the dataset class has a single parameter for metadata, their names are used for differentiation.
    They either end w/ "_scaled" or w/ "_int_categ".

    Args:
        batch (torch.Tensor): batch of data
        feature_name_list (Iterable): list of feature names to collect
        device (torch.device): device to move the metadata vectors to

    Returns:
        Iterable | None: collected scalar metadata tensors (None w/o scalar features)
        Iterable | None: collected categorical metadata tensors (None w/o categorical features)

    Raises:
        ValueError: if a feature name is not found in the batch
        ValueError: if a feature name does not end with "_scaled" or "_int_categ" - cannot differentiate metadata type

    Author: Ayla Schröder
    """

    if feature_name_list is None:
        return None, None

    scalar_metadata_tensors = []
    categorical_metadata_tensors = []

    for feature_name in feature_name_list:
        if feature_name in batch:
            # differentiate scalar & categorical, .to(device) needs to be done for each elem. in list
            if feature_name.endswith("_scaled"):
                scalar_metadata_tensors.append(batch[feature_name].to(device, dtype=torch.float32))
            elif feature_name.endswith("_int_categ"):
                categorical_metadata_tensors.append(batch[feature_name].to(device, dtype=torch.int64))
            else:
                raise ValueError(
                    f"Feature {feature_name} does not end with '_scaled' or '_int_categ', can't determine metadata type"
                )
        else:
            raise ValueError(f"Feature {feature_name} not found in batch")

    # replace empty lists with None
    if not scalar_metadata_tensors:
        scalar_metadata_tensors = None
    if not categorical_metadata_tensors:
        categorical_metadata_tensors = None

    return (
        scalar_metadata_tensors,
        categorical_metadata_tensors,
    )


def model_summary_n_graph(model: torch.nn.Module, tmp_input_data: Union[Iterable, torch.Tensor], OUTDIR: Path):
    """Tabular model summary (torchinfo) & model architecture graph (torchview), saved to OUTDIR.

    Args:
        model (torch.nn.Module): model to be summarized
        tmp_input_data (Union[Iterable, torch.Tensor]): input data for the forward() call of the model,
            either a list of several inputs (
                src: torch.Tensor,
                list_of_scalar_meta_tensors: Iterable (of tensors) = None,
                list_of_categorical_meta_tensors: Iterable (of tensors) = None,
            ) in the metadata case, or a single tensor (src) if no metadata is used.
        OUTDIR (Path): output directory for the model architecture graph

    Author: Ayla Schröder
    """

    # tabular summary of the model architecture & parameters, etc. (torchinfo)
    summary(
        model=model,
        input_data=[x if x is not None else 0 for x in tmp_input_data],  # torchinfo can't deal with None values
        col_names=[
            "input_size",
            "output_size",
            "num_params",
            "params_percent",
            # "kernel_size", "mult_adds", "trainable"
        ],
        col_width=20,
        row_settings=["var_names"],
        depth=5,
    )

    # plot the model architecture
    # more settings possible, e.g. direction how graph is plotted (graph_dir param),
    # check out https://github.com/mert-kurttutan/torchview?tab=readme-ov-file#documentation
    model_graph_c = draw_graph(
        model,
        input_data=tmp_input_data,
        save_graph=True,
        depth=1,  # only top level model layers, tensors & operations shown
        filename="model_architecture_condensed",
        directory=OUTDIR,
    )
    model_graph_c.visual_graph.render(format="svg")

    model_graph_w = draw_graph(
        model,
        input_data=tmp_input_data,
        save_graph=True,
        filename="model_architecture",
        directory=OUTDIR,
    )
    model_graph_w.visual_graph.render(format="svg")


available_lr_scheduler = {
    "ReduceLROnPlateau": optim.lr_scheduler.ReduceLROnPlateau,
    "CyclicLR": optim.lr_scheduler.CyclicLR,
}


def initialize_lr_scheduler(optimizer, training_kwargs, mode: str = "min"):
    """Initialize the LR scheduler from config (training > lr_scheduler & lf_scheduler_params).

    Args:
        optimizer (torch.optim.Optimizer): optimizer to be used with the scheduler
        training_kwargs (dict): training section of the config
        mode (str): only for ReduceLROnPlateau, "min" if lower values of the monitored metric are better (e.g. a
            loss), "max" if higher values are better (e.g. MCC). Overrides a mode in the config.
    Returns:
        torch.optim.lr_scheduler.LRScheduler | ReduceLROnPlateau: initialized LR scheduler

    Author:
        Ayla Schröder
    """
    lr_name = training_kwargs["lr_scheduler"]
    if lr_name not in available_lr_scheduler:
        raise NotImplementedError(f"{lr_name} not supported. Choose from: {', '.join(available_lr_scheduler.keys())}")
    scheduler_class = available_lr_scheduler[lr_name]
    params = dict(training_kwargs["lf_scheduler_params"])
    if lr_name == "ReduceLROnPlateau":
        params["mode"] = mode
    return scheduler_class(optimizer, **params)


class LinearWarmup:
    """Linear increase of the learning rate per training batch, from start_factor * LR to the LR of the optimizer.

    Runs before the LR scheduler takes over, which isn't stepped during the warmup. Its state (steps_done) is part of
    the resume_state of the checkpoints (see save_checkpoint()).

    Author: Ayla Schröder
    """

    def __init__(self, optimizer, warmup_steps: int, start_factor: float = 0.01):
        """
        Args:
            optimizer: optimizer, already at its target LR (so initialize the LR scheduler first)
            warmup_steps (int): number of training batches until the target LR is reached
            start_factor (float): fraction of the target LR to start from
        """
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.start_factor = start_factor
        self.target_lrs = [group["lr"] for group in optimizer.param_groups]
        self.steps_done = 0
        self._set_lr()

    @property
    def active(self) -> bool:
        """whether the warmup is still running"""
        return self.steps_done < self.warmup_steps

    def _set_lr(self):
        """set the LR of every param group to its warmup fraction of the target LR"""
        factor = self.start_factor + (1 - self.start_factor) * self.steps_done / self.warmup_steps
        for group, target_lr in zip(self.optimizer.param_groups, self.target_lrs):
            group["lr"] = factor * target_lr

    def step(self):
        """after every training batch: increase the LR"""
        self.steps_done += 1
        self._set_lr()


def initialize_lr_warmup(optimizer, training_kwargs, steps_per_epoch: int) -> LinearWarmup | None:
    """Initialize the LR warmup from config (optional: training > warmup with the keys epochs & start_factor).

    Args:
        optimizer: optimizer to be used with the warmup, LR scheduler already initialized
        training_kwargs: training kwargs from config
        steps_per_epoch (int): number of training batches per epoch
    Returns:
        LinearWarmup | None: None, if there is no warmup in the config

    Author: Ayla Schröder
    """
    warmup_kwargs = training_kwargs.get("warmup")
    if not warmup_kwargs or not warmup_kwargs.get("epochs"):
        return None
    return LinearWarmup(
        optimizer,
        warmup_steps=round(warmup_kwargs["epochs"] * steps_per_epoch),
        start_factor=warmup_kwargs.get("start_factor", 0.01),
    )


# ChargeStateDataset arguments that determine the processed data; a cached dataset is only reused if they all match
_PROCESSING_KEYS = (
    "data_source",
    "val_data_source",
    "test_data_source",
    "data_format",
    "sequence_column",
    "label_column",
    "model_features",
    "dataset_columns_to_keep",
    "max_seq_len",
    "encoding_scheme",
    "with_termini",
)


def _load_or_build_dataset(dataset_kwargs: dict, cache_dir: str | None) -> ChargeStateDataset:
    """Reuse a processed ChargeStateDataset from cache_dir if its settings match, else process the data & save it there.

    A cache with different processing settings is replaced. batch_size & shuffle are not part of the processed data,
    they are always taken from dataset_kwargs. An alphabet of None (learned by dlomix) matches any cached alphabet.

    Args:
        dataset_kwargs (dict): all arguments for ChargeStateDataset.
        cache_dir (str | None): directory for the processed dataset; None disables caching.
    Returns:
        ChargeStateDataset: the dataset.

    Author: Ayla Schröder
    """
    if cache_dir is None:
        return ChargeStateDataset(**dataset_kwargs)

    # settings missing in the config (e.g. with_termini) are compared by their ChargeStateDataset default, as saved
    defaults = {
        name: param.default
        for name, param in inspect.signature(ChargeStateDataset.__init__).parameters.items()
        if param.default is not inspect.Parameter.empty
    }

    def _normalized(kwargs: dict) -> str:
        """the processing settings of dataset kwargs (w/ ChargeStateDataset defaults) as comparable string"""
        label = kwargs.get("label_column")
        kwargs = {**defaults, **kwargs, "label_column": [label] if isinstance(label, str) else label}
        return json.dumps({k: kwargs.get(k) for k in _PROCESSING_KEYS}, sort_keys=True, default=str)

    if Path(cache_dir).exists():
        data = load_processed_dataset(cache_dir)
        saved = vars(data._config)
        alphabet_matches = dataset_kwargs.get("alphabet") is None or dataset_kwargs["alphabet"] == saved.get("alphabet")
        if _normalized(dataset_kwargs) == _normalized(saved) and alphabet_matches:
            print(f"Reusing processed dataset from {cache_dir}")
            data.batch_size = dataset_kwargs["batch_size"]
            data.shuffle = dataset_kwargs.get("shuffle", False)
            return data
        print(f"Processed dataset in {cache_dir} was made with other settings, processing again")

    data = ChargeStateDataset(**dataset_kwargs)
    data.save_to_disk(cache_dir, overwrite=True)
    return data


def get_data(config, device):
    """Initialize the dataset (train, val & optional test dataloaders incl. metadata; reused from the processed
    dataset cache, if its settings match) & example input data for the model summary & graph.

    Args:
        config: wandb config (paths as str, ChargeStateDataset can't handle Paths)
        device (torch.device): device of the example input data
    Returns:
        tuple: ChargeStateDataset, example input data (src or [src, scalar metadata, categorical metadata])

    Author:
        Ayla Schröder
    """
    dataset_kwargs = {
        **config.data,
        **config.shared_of_data_n_training,
        **config.shared_of_data_n_model,
    }
    data = _load_or_build_dataset(dataset_kwargs, config.general.get("processed_dataset_dir"))

    # create example data
    # Size of each input data dimension (via input_size), or example input (via input_data)
    # | for cs model, use input_data
    tmp_batch = next(iter(data.tensor_train_data))

    if config.shared_of_data_n_training["model_features"] is None:
        tmp_input_data = (
            tmp_batch[config.shared_of_data_n_training["sequence_column"]].to(device),
        )  # first input to model forward call: 1 batch of encoded seq.
    else:
        # extract the metadata tensors & their dimensions from first batch - used for model summary & for model init.
        tmp_scalar_meta, tmp_cat_meta = metadata_tensor_collector(
            tmp_batch, config.shared_of_data_n_training["model_features"], device
        )
        tmp_input_data = [
            tmp_batch[config.shared_of_data_n_training["sequence_column"]].to(
                device
            ),  # first input to model forward call: 1 batch of encoded seq.
            # second & third input to model forward call: lists of scalar & categorical 1D metadata features;
            # generating method already sends them to device
            tmp_scalar_meta,
            tmp_cat_meta,
        ]

    return data, tmp_input_data


def _add_batch_nr(trimmed: dict | None, b_nr: int) -> dict | None:
    """Annotate every trimmed sample of a batch with the number of the batch it comes from."""
    if trimmed is not None:
        trimmed["batch_nr"] = torch.full_like(trimmed["loss"], b_nr, dtype=torch.long)
    return trimmed


def _concat_trimmed(trimmed_batches: list) -> dict | None:
    """Combine the trimmed samples of all batches of an epoch into one dict of tensors.

    Args:
        trimmed_batches (list): per-batch trimmed dicts (prediction, label, loss, sequence, batch_nr),
            batches without trimmed samples are None and skipped.
    Returns:
        dict | None: same keys, tensors concatenated across batches; None if nothing was trimmed.
    """
    trimmed_batches = [t for t in trimmed_batches if t is not None]
    if len(trimmed_batches) == 0:
        return None
    combined = {}
    for key in ("prediction", "label", "loss", "batch_nr"):
        combined[key] = torch.cat([t[key] for t in trimmed_batches])
    if all(t["sequence"] is not None for t in trimmed_batches):
        combined["sequence"] = torch.cat([t["sequence"] for t in trimmed_batches])
    else:
        combined["sequence"] = None
    return combined


def train_one_epoch(
    model,
    train_loader,
    data_column_kwargs,
    optimizer,
    criterion,
    loss_percentile_excl_from_mean,
    multimodal_weighting,
    scheduler,
    training_kwargs,
    device,
    train_step_count_start=0,
    return_trimmed=False,
    warmup=None,
    multi_cs_weight=1.0,
):
    """Train the model for one epoch

    Args:
        model (torch.nn.Module): model to be trained
        train_loader: training data loader
        data_column_kwargs (dict): data column kwargs from config (sequence, label & metadata columns)
        optimizer (torch.optim.Optimizer): optimizer to be used
        criterion (torch.nn.Module): loss criterion to be used
        loss_percentile_excl_from_mean (float | None): percentile of worst predictions to exclude from mean loss
            calculation (loss trimming)
        multimodal_weighting (bool): gradual weighting by the number of CSs (multi_cs_weight * (number of CSs - 1)),
            see loss_utils.multi_cs_sample_weights()
        scheduler: learning rate scheduler (stepped per batch, except ReduceLROnPlateau)
        training_kwargs (dict): training section of the config
        device (torch.device): device to be used
        train_step_count_start (int, optional): starting training step count. Defaults to 0.
        return_trimmed (bool, optional): whether to return the trimmed samples. Defaults to False.
        warmup (LinearWarmup, optional): LR warmup, the LR scheduler isn't stepped while it's active. Defaults to None.
        multi_cs_weight (float, optional): loss weight of multi-CS (w/ multimodal_weighting: 2-CS) samples, see
            loss_utils.multi_cs_sample_weights(). Defaults to 1.0 (no weighting).
    Returns:
        float: sum of training losses for the epoch
        int: updated training step count
        trimmed : dict | None
            Trimmed samples of all batches of the epoch, tensors concatenated. Dict with keys:
            prediction, label, loss, sequence, batch_nr (per sample); None if return_trimmed=False
            or nothing was trimmed.

    Author:
        Ayla Schröder
    """
    model.train()
    train_step_count = train_step_count_start
    train_loss_sum = 0.0
    trimmed_batches = []

    for b_nr, batch in enumerate(train_loader, start=1):
        train_seq = batch[data_column_kwargs["sequence_column"]].to(device, dtype=torch.long)
        train_label = batch[data_column_kwargs["label_column"]].to(device, dtype=torch.float32)

        scalar_meta, cat_meta = metadata_tensor_collector(batch, data_column_kwargs["model_features"], device)

        optimizer.zero_grad()

        prediction = model(
            src=train_seq,
            list_of_scalar_meta_tensors=scalar_meta,
            list_of_categorical_meta_tensors=cat_meta,
        )

        train_loss, trimmed = calc_mean_loss(
            prediction=prediction,
            label=train_label,
            criterion=criterion,
            loss_percentile_excl_from_mean=loss_percentile_excl_from_mean,
            multimodal_weighting=multimodal_weighting,
            return_trimmed=return_trimmed,
            sample_sequences=train_seq,
            multi_cs_weight=multi_cs_weight,
        )
        trimmed_batches.append(_add_batch_nr(trimmed, b_nr))

        train_loss.backward()
        optimizer.step()

        # per batch LR updates
        if warmup is not None and warmup.active:
            warmup.step()
        elif training_kwargs["lr_scheduler"] == "CyclicLR":
            scheduler.step()

        train_step_count += len(train_seq)
        train_loss_sum += train_loss.item()

    return train_loss_sum, train_step_count, _concat_trimmed(trimmed_batches)


# loss-independent validation score of CSD models for the early stopper & ReduceLROnPlateau (lower = better): the RPS
# averaged w/ equal weight over single- & multi-CS sequences (macro average), see csd_monitor_score()
CSD_MONITOR_KEY = "val_rps_macro"
CSD_MONITOR_METRICS = ("rps_single_cs", "rps_multi_cs")


def csd_monitor_score(eval_metrics: dict) -> float:
    """Loss-independent validation score of CSD models (CSD_MONITOR_KEY): 1/2 * (RPS_single-CS + RPS_multi-CS).

    The same score for every loss, so all models are stopped & their LR reduced by the same yardstick; the macro
    average keeps the single-CS sequences (~77 % of the data) from dominating. A CS category w/o sequences (NaN) is
    left out.

    Args:
        eval_metrics (dict): means across the validation set, see evaluation_utils.eval_metric_means()

    Returns:
        float: the score (NaN if neither category has sequences)

    Author: Ayla Schröder
    """
    values = [eval_metrics.get(m, float("nan")) for m in CSD_MONITOR_METRICS]
    values = [v for v in values if v == v]  # w/o NaN
    return sum(values) / len(values) if values else float("nan")


def validate_one_epoch(
    model,
    val_loader,
    data_column_kwargs,
    criterion,
    loss_percentile_excl_from_mean,
    multimodal_weighting,
    device,
    num_charges: int,
    csd_eval_metrics: bool = True,
    return_trimmed: bool = False,
    multi_cs_weight: float = 1.0,
) -> tuple[dict, dict | None]:
    """Validate the model for one epoch (all model flavours; dominant CS models: see validate_one_epoch_dom_cs()).

    The predictions of all batches are collected first & the loss & every metric are calculated once across the whole
    validation set, so they don't depend on how the (unshuffled) validation data is split into batches - also the
    trimming & the multimodal weights (normalized over the whole validation set).

    Args:
        model (torch.nn.Module): model to be validated
        val_loader: validation data loader
        data_column_kwargs (dict): data column kwargs from config
        criterion (torch.nn.Module): loss criterion to be used
        loss_percentile_excl_from_mean (float | None): percentile of worst predictions to exclude from mean loss
            calculation (loss trimming)
        multimodal_weighting (bool): gradual weighting by the number of CSs (multi_cs_weight * (number of CSs - 1)),
            see loss_utils.multi_cs_sample_weights()
        device (torch.device): device to be used
        num_charges (int): number of charge states (classes) of the model
        csd_eval_metrics (bool): whether to compute the fixed set of sequence-wise CSD evaluation metrics
            (evaluation_utils.DEFAULT_SEQ_METRICS) on the probabilities of the model (model.to_probabilities(), the
            output normalization of the model) & the loss-independent monitor score (csd_monitor_score()); only
            meaningful for CSD (relative) models
        return_trimmed (bool): whether to return trimmed samples
        multi_cs_weight (float): loss weight of multi-CS (w/ multimodal_weighting: 2-CS) samples, see
            loss_utils.multi_cs_sample_weights(); only for the loss, not for the metrics & the monitor score
    Returns:
        dict: across the whole validation set
            val_loss: mean loss (w/ trimming & sample weighting, as in training)
            val_loss_untrimmed: mean loss w/o trimming (= val_loss if there is no trimming)
            dom_cs_mcc: MCC of the dominant CS (argmax of label vs. argmax of prediction), no trimming, no weighting
            w/ csd_eval_metrics: val_{metric}_{single_cs|multi_cs} (means, see evaluation_utils.eval_metric_means())
                & CSD_MONITOR_KEY (csd_monitor_score()), and val_within_peptide_* (evaluation_utils.
                within_peptide_agreement(): differences between the observations of the same peptide, identified by
                its encoded sequence)
        trimmed : dict | None
            Trimmed samples, dict with keys: prediction, label, loss, sequence, batch_nr (per sample; batch_nr 1: the
            whole validation set); None if return_trimmed=False or nothing was trimmed.

    Author:
        Ayla Schröder
    """
    model.eval()
    predictions, labels, sequences = [], [], []

    with torch.no_grad():
        for val_batch in val_loader:
            val_seq = val_batch[data_column_kwargs["sequence_column"]].to(device, dtype=torch.long)
            scalar_meta, cat_meta = metadata_tensor_collector(val_batch, data_column_kwargs["model_features"], device)
            predictions.append(
                model(
                    src=val_seq,
                    list_of_scalar_meta_tensors=scalar_meta,
                    list_of_categorical_meta_tensors=cat_meta,
                )
            )
            labels.append(val_batch[data_column_kwargs["label_column"]].to(device, dtype=torch.float32))
            if return_trimmed or csd_eval_metrics:
                sequences.append(val_seq.cpu())  # the peptide identity

        prediction = torch.cat(predictions)
        label = torch.cat(labels)

        val_loss, trimmed = calc_mean_loss(
            prediction=prediction,
            label=label,
            criterion=criterion,
            loss_percentile_excl_from_mean=loss_percentile_excl_from_mean,
            multimodal_weighting=multimodal_weighting,
            return_trimmed=return_trimmed,
            sample_sequences=torch.cat(sequences).to(device) if return_trimmed else None,
            multi_cs_weight=multi_cs_weight,
        )
        if loss_percentile_excl_from_mean is None:
            val_loss_untrimmed = val_loss
        else:
            val_loss_untrimmed, _ = calc_mean_loss(
                prediction=prediction,
                label=label,
                criterion=criterion,
                multimodal_weighting=multimodal_weighting,
                multi_cs_weight=multi_cs_weight,
            )

        metrics = {
            "val_loss": val_loss.item(),
            "val_loss_untrimmed": val_loss_untrimmed.item(),
            # 0-based dominant CS
            "dom_cs_mcc": dominant_cs_mcc(
                torch.argmax(prediction, dim=1).cpu(), torch.argmax(label, dim=1).cpu(), num_charges, one_based=False
            ),
        }

        if csd_eval_metrics:
            # evaluation metrics expect probability vectors: the output normalization of the model
            eval_metrics = eval_metric_means(
                apply_eval_metrics_mean_across_seq(
                    predicted_label=model.to_probabilities(prediction), actual_label=label
                )
            )
            metrics.update({f"val_{key}": value for key, value in eval_metrics.items()})
            metrics[CSD_MONITOR_KEY] = csd_monitor_score(eval_metrics)
            # differences between the observations (raw files) of the same peptide
            metrics.update(
                {
                    f"val_{key}": value
                    for key, value in within_peptide_agreement(
                        model.to_probabilities(prediction), label, torch.cat(sequences)
                    ).items()
                }
            )

    return metrics, _concat_trimmed([_add_batch_nr(trimmed, 1)])


def validate_one_epoch_dom_cs(
    model,
    val_loader,
    data_column_kwargs,
    criterion,
    device,
    num_charges: int,
) -> dict:
    """Validate a dominant CS model for one epoch, w/o any loss trimming.

    The predictions of all batches are collected first & every metric is calculated once across the whole validation
    set. Thus the metrics don't depend on how the validation data is split into batches (dlomix never shuffles it, so
    its batches can be very unequal, e.g. 1 project each).

    Args:
        model (torch.nn.Module): model to be validated
        val_loader: validation data loader
        data_column_kwargs: data column kwargs from config
        criterion (torch.nn.Module): loss criterion of the training (trimming is not applied here)
        device: device to be used
        num_charges (int): number of charge states (classes) of the model
    Returns:
        dict: across the whole validation set
            val_loss: mean loss
            dom_cs_mcc: multiclass MCC of the dominant CS
            dom_cs_error: mean error of the dominant CS, predicted - actual (> 0: CS predicted too high)
            dom_cs_abs_error: mean absolute error of the dominant CS

    Author:
        Ayla Schröder
    """
    model.eval()
    predictions, labels = [], []

    with torch.no_grad():
        for val_batch in val_loader:
            val_seq = val_batch[data_column_kwargs["sequence_column"]].to(device, dtype=torch.long)
            scalar_meta, cat_meta = metadata_tensor_collector(val_batch, data_column_kwargs["model_features"], device)

            predictions.append(
                model(
                    src=val_seq,
                    list_of_scalar_meta_tensors=scalar_meta,
                    list_of_categorical_meta_tensors=cat_meta,
                )
            )
            labels.append(val_batch[data_column_kwargs["label_column"]].to(device, dtype=torch.float32))

        prediction = torch.cat(predictions)
        label = torch.cat(labels)
        # per-sample losses if the criterion has reduction="none" (needed for trimming during training), else the mean
        val_loss = calc_loss(prediction, label, criterion).mean().item()

    pred_dom_cs = torch.argmax(prediction, dim=1).cpu()
    label_dom_cs = torch.argmax(label, dim=1).cpu()
    dom_cs_error = (pred_dom_cs - label_dom_cs).float()

    return {
        "val_loss": val_loss,
        "dom_cs_mcc": dominant_cs_mcc(pred_dom_cs, label_dom_cs, num_charges, one_based=False),
        "dom_cs_error": dom_cs_error.mean().item(),
        "dom_cs_abs_error": dom_cs_error.abs().mean().item(),
    }


def save_known_pids(config: dict) -> None:
    """Save the projects (PIDs) the model is trained on as `known_pids.csv` in the output dir as defined in the config.

    Needed later for the PID calibration of unseen datasets (see calibration_utils.load_known_pid_map()).
    Reads only the columns PXD_id & PXD_id_int_categ from the training data. Skipped, if the model
    doesn't use PID as metadata.

    Args:
        config (dict): parsed config (see load_n_parse_config()).

    Author:
        Ayla Schröder
    """
    if "PXD_id_int_categ" not in (config["shared_of_data_n_training"]["model_features"] or []):
        print("PID is not a model feature - known_pids.csv not written")
        return

    columns = ["PXD_id", "PXD_id_int_categ"]
    data_source = config["data"]["data_source"]
    if config["data"]["data_format"] == "parquet":
        known = pd.read_parquet(data_source, columns=columns)
    elif config["data"]["data_format"] == "csv":
        known = pd.read_csv(data_source, usecols=columns)
    else:
        print(f"data_format {config['data']['data_format']} not supported - known_pids.csv not written")
        return

    known = known.drop_duplicates().sort_values("PXD_id_int_categ")
    known.to_csv(Path(config["general"]["output_dir"]) / "known_pids.csv", index=False)


def save_known_rids(config: dict) -> None:
    """Save the raw files (RIDs) the model is trained on, w/ their project, as `known_rids.csv` in the output dir as
    defined in the config.

    Needed later for the RID calibration of unseen datasets (see calibration_utils.load_known_rid_map()).
    Reads only the columns PXD_id, PXD_id_int_categ, raw_file & raw_file_int_categ from the training data. Skipped,
    if the model doesn't use RID as metadata.

    Args:
        config (dict): parsed config (see load_n_parse_config()).

    Author:
        Ayla Schröder
    """
    if "raw_file_int_categ" not in (config["shared_of_data_n_training"]["model_features"] or []):
        print("RID is not a model feature - known_rids.csv not written")
        return

    columns = ["PXD_id", "PXD_id_int_categ", "raw_file", "raw_file_int_categ"]
    data_source = config["data"]["data_source"]
    if config["data"]["data_format"] == "parquet":
        known = pd.read_parquet(data_source, columns=columns)
    elif config["data"]["data_format"] == "csv":
        known = pd.read_csv(data_source, usecols=columns)
    else:
        print(f"data_format {config['data']['data_format']} not supported - known_rids.csv not written")
        return

    known = known.drop_duplicates().sort_values("raw_file_int_categ")
    known.to_csv(Path(config["general"]["output_dir"]) / "known_rids.csv", index=False)
