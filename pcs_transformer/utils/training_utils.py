"""Pytorch model training functionalities

Author: Ayla Schröder
"""

from pathlib import Path
from typing import Iterable, Tuple, Union

import torch
from torchinfo import summary
from torchview import draw_graph


class EarlyStopper:
    """Early stopping class to stop training if validation loss does not improve for a certain number of epochs

    adjusted from https://stackoverflow.com/a/73704579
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

    def early_stop(self, validation_loss: float, model: torch.nn.Module) -> bool:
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
        return None, None, None

    scalar_metadata_tensors = []
    categorical_metadata_tensors = []
    categorical_metadata_nr_cat = []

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
                categorical_metadata_nr_cat.append(
                    torch.unique(batch[feature_name]).numel()
                )  # number of unique values == categories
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
    if not categorical_metadata_nr_cat:
        categorical_metadata_nr_cat = None

    return (
        scalar_metadata_tensors,
        categorical_metadata_tensors,
        categorical_metadata_nr_cat,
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
        input_data=tmp_input_data
        if len(tmp_input_data) < 2
        else tmp_input_data[:-1],  # need to remove last param (meta_integration_way)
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
