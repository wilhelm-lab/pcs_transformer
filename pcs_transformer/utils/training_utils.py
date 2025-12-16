"""Pytorch model training functionalities

Author: Ayla Schröder
"""

import random
from pathlib import Path
from typing import Iterable, Tuple, Union

import numpy as np
import torch
from torchinfo import summary
from torchview import draw_graph


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch):
    """save training checkpoint
    Args:
        path (Path): path to save the checkpoint
        model: model to save
        optimizer: optimizer to save
        scheduler: scheduler to save
        epoch: current epoch number
    """
    torch.save(
        {
            "epoch": epoch,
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
    ckpt = torch.load(path, map_location="cpu")

    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])

    if ckpt["scheduler_state"] and scheduler:
        scheduler.load_state_dict(ckpt["scheduler_state"])

    epoch = ckpt["epoch"]
    torch.set_rng_state(ckpt["torch_rng"])
    torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
    np.random.set_state(ckpt["numpy_rng"])
    random.setstate(ckpt["python_rng"])

    return epoch


class EarlyStopper:
    """Early stopping class to stop training if validation loss does not improve for a certain number of epochs

    adjusted from https://stackoverflow.com/a/73704579

    Author:
        Ayla Schröder
    """

    def __init__(self, patience: int = 1, min_delta: float = 0):
        """
        Args:
            patience (int): number of epochs with no improvement after which training will be stopped
            min_delta (float): minimum change to be considered an improvement
        """
        self.patience = patience
        self.min_delta = min_delta

        self.epochs_wo_improvement = 0
        self.min_validation_loss = float("inf")
        self.best_model_state = None

    def early_stop(
        self, validation_loss, model, optimizer, scheduler, epoch, path: Path
    ) -> bool:
        """Check if the validation loss has improved and update the model state accordingly

        Args:
            validation_loss (float): current validation loss
            model (torch.nn.Module): model to be saved if validation loss improves

        Returns:
            bool: True if training should be stopped, False otherwise
        """

        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.epochs_wo_improvement = 0
            self.best_model_state = model.state_dict()
            # save best model state
            save_checkpoint(
                path=path / "checkpoint_best_model.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
            )

        # val loss is increasing again (more than just fluctuation)
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.epochs_wo_improvement += 1
            if self.epochs_wo_improvement >= self.patience:
                return True

        return False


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
        Iterable: collected scalar metadata tensors
        Iterable: collected categorical metadata tensors
        Iterable: the numbers of categories for each categorical metadata tensor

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
                scalar_metadata_tensors.append(
                    batch[feature_name].to(device, dtype=torch.float32)
                )
            elif feature_name.endswith("_int_categ"):
                categorical_metadata_tensors.append(
                    batch[feature_name].to(device, dtype=torch.int64)
                )
            else:
                raise ValueError(
                    f"Feature {feature_name} does not end with '_scaled' or '_int_categ', cannot determine metadata type"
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


def model_summary_n_graph(
    model: torch.nn.Module, tmp_input_data: Union[Iterable, torch.Tensor], OUTDIR: Path
):
    """tabular summary & model architecture graph

    Args:
        model (torch.nn.Module): model to be summarized
        tmp_input_data (Union[Iterable, torch.Tensor]): input data for the forward() call of the model,
            either a list of several inputs (src: torch.Tensor, list_of_scalar_meta_tensors: Iterable (of tensors) = None,
            list_of_categorical_meta_tensors: Iterable (of tensors) = None, meta_integration_way: str = "pre_transf_concat")
            in the metadata case, or a single tensor (src) if no metadata is used.
        OUTDIR (Path): output directory for the model architecture graph

    Author: Ayla Schröder
    """

    # tabular summary of the model architecture & parameters, etc. (torchinfo)
    summary(
        model=model,
        input_data=[
            x if x is not None else 0 for x in tmp_input_data
        ],  # torchinfo can't deal with None values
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
