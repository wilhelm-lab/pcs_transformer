"""Pytorch model training functionalities

Author: Ayla Schröder
"""

import random
import os
import pickle
import re
from pathlib import Path
from typing import Iterable, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from dlomix.data.charge_state import ChargeStateDataset
from dlomix.data import load_processed_dataset
from dlomix.constants import PTMS_ALPHABET
from torchinfo import summary
from torchview import draw_graph

from .evaluation_utils import apply_eval_metrics_batchwise, global_multiclass_classification_eval_metrices
from .loss_utils import calc_loss


def add_modifications_to_alphabet(alphabet):
    """
    Addition of modifications and modification-substitution combinations to the alphabet.
    
    :param dict alphabet: The alphabet containing the encoding for each possible token into a number.

    :return: A dictionary containing the input alphabet with additional assignments. 
    """
    alphabet["C[UNIMOD:6]"] = 57
    alphabet["[UNIMOD:27]-"] = 58
    alphabet["[UNIMOD:28]-"] = 59
    alphabet["[UNIMOD:36]-"] = 60
    # additional assignements are already present in the following file
    with open('/cmnfs/home/students/a.seitz/data/saved_gained_atoms.pkl', 'rb') as file:
        gained_atoms = pickle.load(file)
    subs = pd.read_csv('/cmnfs/home/students/a.seitz/data/aa_substitutions_list.csv')
    # parse saved_gained_atoms file
    for unimod in gained_atoms.keys():
        if unimod in alphabet.keys():
            continue
        # find the number with which the modification or modification-substitution should be encoded
        if len(re.findall('UNIMOD:', unimod)) == 1:
            unimod_id = int(re.sub(r'\w?\[UNIMOD:', '', unimod)[:-1])
            if unimod_id not in list(subs['record_id']):
                continue
            orig_aa = subs.loc[subs['record_id'] == unimod_id, 'to_aa'].item()
            encoded_number = alphabet[orig_aa]
        else:
            wo_mod = re.sub(r'\[UNIMOD:\d{1,4}\]$', '', unimod)
            unimod_id = int(re.sub(r'\w?\[UNIMOD:', '', wo_mod)[:-1])
            if unimod_id not in list(subs['record_id']):
                continue
            orig_aa = subs.loc[subs['record_id'] == unimod_id, 'to_aa'].item()
            mod = re.findall(r'\[UNIMOD:\d{1,4}\]$', unimod)[0]
            encoded_number = alphabet[f'{orig_aa}{mod}']
        alphabet[unimod] = encoded_number
    return alphabet


def load_data(config: dict, alphabet: dict) -> ChargeStateDataset:
    """Check if the data that are needed have already been processed and saved previously. If so, the saved data is read again,
    else, the data is processed.

    Args:
        config (dict): the config read from the config file that is created upon calling the run script for the model training
        alphabet (dict): the alphabet that is used to encode the precursor sequences

    Returns:
        ChargeStateDataset: the dataset using the dlomix dataset implementation

    Raises:
        ValueError: if neither a data_source nor a test_data_source is configured

    Author: Annette Seitz
    """
    DATASET_DIR = Path("/cmnfs/proj/CSD_pred/processed_datasets/preprocessed_datasets")

    # generate name for directory in which data would be stored:
    # first part: splits that are used/generated: train-val, train-val0.2, test, ...
    # second part: file name of data or test_data
    # third part: batch size
    # additional: _preprocessed
    # example: train-val_repo_pt_incl_ptm_incl_nontryptic_much_augm_26624_preprocessed
    if "data_source" in config['data'].keys():
        splits = "train"
        if "val_data_source" in config['data'].keys():
            splits = f"{splits}-val"
        else:
            splits = f"{splits}-val{config['data']['val_ratio']}"
        if "test_data_source" in config['data'].keys():
                splits = f"{splits}-test"
        dataset_name_split = re.split("/", config['data']['data_source'])
        dataset_name = re.sub("train", "", dataset_name_split[-1])
        dataset_name = re.sub(".parquet", "", dataset_name)
        dataset_name = dataset_name[1:] if dataset_name.startswith('_') else dataset_name
        name = f"{splits}_{dataset_name}_{config['data']['batch_size']}_preprocessed"
    elif "test_data_source" in config['data'].keys():
        dataset_name = re.sub("test", "", config['data']['test_data_source'])
        name = f"test_{dataset_name}_{config['data']['batch_size']}_preprocessed"
    else:
        raise ValueError("No path to input data set in config file.")

    # check if dataset already processed
    # if already processed, load preprocessed data
    if name in os.listdir(DATASET_DIR):
        print('Dataset has already been processed. Loading from disk.')
        dataset = load_processed_dataset(DATASET_DIR / name)
    # if not processed, load data and store processed data
    else:
        print('Dataset needs to be processed first. This can take some time.')
        alphabet = add_modifications_to_alphabet(alphabet)
        dataset = ChargeStateDataset(
            **config['data'],
            **config['shared_of_data_n_training'],
            max_seq_len=config["shared_of_data_n_model"]["max_seq_len"],
            alphabet=alphabet,
        )
        if config['load_data']["save"]:
            dataset.save_to_disk(DATASET_DIR / name)
            print(f'Dataset was saved to disk ({DATASET_DIR}/{name}).')

    return dataset


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch):
    """save training checkpoint
    Args:
        path (Path): path to save the checkpoint
        model: model to save
        optimizer: optimizer to save
        scheduler: scheduler to save
        epoch: current epoch number
    """
    model_to_save = model.module if hasattr(model, "module") else model # added for parallelization
    torch.save(
        {
            "epoch": epoch,
            "model_state": model_to_save.state_dict(),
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


available_lr_scheduler = {
    "ReduceLROnPlateau": optim.lr_scheduler.ReduceLROnPlateau,
    "CyclicLR": optim.lr_scheduler.CyclicLR,
}


def initialize_lr_scheduler(optimizer, training_kwargs):
    """Initialize LR scheduler from config.
    Args:
        optimizer (_type_): optimizer to be used with the scheduler
        training_kwargs (_type_): training kwargs from config
    Returns:
        _type_: initialized LR scheduler

    Author:
        Ayla Schröder
    """
    lr_name = training_kwargs["lr_scheduler"]
    if lr_name not in available_lr_scheduler:
        raise NotImplementedError(
            f"{lr_name} not supported. Choose from: {', '.join(available_lr_scheduler.keys())}"
        )
    scheduler_class = available_lr_scheduler[lr_name]
    return scheduler_class(optimizer, **training_kwargs["lf_scheduler_params"])


def get_data(config, device):
    """Initialize dataset class and create example data for model summary & graph

    data contains torch dataloaders for train, val (& test) - incl. metadata, ChargeStateDataset can't handle Paths

    Args:
        config (_type_): wandb config
        device (_type_): device to be used
    Returns:
        _type_: dataset class instance, example input data for model summary & graph

    Author:
        Ayla Schröder
    """
    PTMS_ALPHABET = add_modifications_to_alphabet(PTMS_ALPHABET)
    data = load_data(config, PTMS_ALPHABET)

    # create example data
    # Size of each input data dimension (via input_size), or example input (via input_data) | for cs model, use input_data
    tmp_batch = next(iter(data.tensor_train_data))

    if config.shared_of_data_n_training["model_features"] is None:
        tmp_input_data = (
            tmp_batch[config.shared_of_data_n_training["sequence_column"]].to(device),
        )  # first input to model forward call: 1 batch of encoded seq.
    else:
        # extract the metadata tensors & their dimensions from first batch - used for model summary & for model initialization
        tmp_scalar_meta, tmp_cat_meta = metadata_tensor_collector(
            tmp_batch, config.shared_of_data_n_training["model_features"], device
        )
        tmp_input_data = [
            tmp_batch[config.shared_of_data_n_training["sequence_column"]].to(
                device
            ),  # first input to model forward call: 1 batch of encoded seq.
            # second & third input to model forward call: lists of scalar & categorical 1D metadata features; generating method already sends them to device
            tmp_scalar_meta,
            tmp_cat_meta,
        ]

    return data, tmp_input_data


def _log_training_batch(
    epoch, b_nr, train_seq_len, train_loss_item, scheduler, training_kwargs
):
    """Log training info per batch to wandb

    Args:
        epoch (_type_): current epoch
        b_nr (_type_): current batch number
        train_seq_len (_type_): current training step count (number of sequences seen so far)
        train_loss_item (_type_): training loss for current batch
        scheduler (_type_): learning rate scheduler
        training_kwargs (_type_): training kwargs from config

    Author:
        Ayla Schröder
    """
    training_logging = {
        "epoch": epoch,
        "train_batch_nr": b_nr,
        "train_step": train_seq_len,
        "train_loss_per_batch": train_loss_item,
    }
    if training_kwargs["lr_scheduler"] == "CyclicLR":
        scheduler.step()
        training_logging["current_lr"] = scheduler.get_last_lr()[0]
    #wandb.log(training_logging)


def train_one_epoch(
    model,
    train_loader,
    data_column_kwargs,
    optimizer,
    criterion,
    loss_percentile_excl_from_mean,
    scheduler,
    training_kwargs,
    device,
    train_step_count_start=0,
):
    """Train the model for one epoch
    Args:
        model (_type_): model to be trained
        train_loader (_type_): training data loader
        data_column_kwargs (_type_): data column kwargs from config
        optimizer (_type_): optimizer to be used
        criterion (_type_): loss criterion to be used
        loss_percentile_excl_from_mean (_type_): percentile of worst predictions to exclude from mean loss calculation
        scheduler (_type_): learning rate scheduler
        training_kwargs (_type_): training kwargs from config
        device (_type_): device to be used
        train_step_count_start (int, optional): starting training step count. Defaults to 0.
    Returns:
        _type_: sum of training losses for the epoch, updated training step count

    Author:
        Ayla Schröder
    """
    model.train()
    train_step_count = train_step_count_start
    train_loss_sum = 0.0

    for b_nr, batch in enumerate(train_loader, start=1):
        train_seq = batch[data_column_kwargs["sequence_column"]].to(
            device, dtype=torch.long # torch.int16??
        )
        train_label = batch[data_column_kwargs["label_column"]].to(
            device, dtype=torch.float32
        )

        scalar_meta, cat_meta = metadata_tensor_collector(
            batch, data_column_kwargs["model_features"], device
        )

        # TODO add argument data_column_kwargs for those too
        atom_loss = batch["mod_loss"].to(
            device, dtype=torch.float32
        )
        atom_gain = batch["mod_gain"].to(
            device, dtype=torch.float32
        )

        optimizer.zero_grad()

        prediction = model(
            inputs={data_column_kwargs["sequence_column"]: train_seq, 'mod_loss': atom_loss, 'mod_gain': atom_gain},
            list_of_scalar_meta_tensors=scalar_meta,
            list_of_categorical_meta_tensors=cat_meta,
        )

        train_loss = calc_loss(
            prediction, train_label, criterion, loss_percentile_excl_from_mean
        )
        train_loss.backward(torch.ones_like(train_loss))
        optimizer.step()

        train_step_count += len(train_seq)
        train_loss_sum += train_loss.item()

        # works no longer - but also not critical
        # _log_training_batch(
        #     epoch=wandb.run.step if wandb.run is not None else 0,
        #     b_nr=b_nr,
        #     train_seq_len=train_step_count,
        #     train_loss_item=train_loss.item(),
        #     scheduler=scheduler,
        #     training_kwargs=training_kwargs,
        # )

    return train_loss_sum, train_step_count


def validate_one_epoch(
    model,
    val_loader,
    data_column_kwargs,
    criterion,
    loss_percentile_excl_from_mean,
    training_kwargs,
    device,
):
    """Validate the model for one epoch
    Args:
        model (_type_): model to be validated
        val_loader (_type_): validation data loader
        data_column_kwargs (_type_): data column kwargs from config
        criterion (_type_): loss criterion to be used
        loss_percentile_excl_from_mean (_type_): percentile of worst predictions to exclude from mean loss calculation
        training_kwargs (_type_): training kwargs from config
        device (_type_): device to be used
    Returns:
        _type_: sum of validation losses for the epoch, evaluation metrics per batch

    Author:
        Ayla Schröder
    """
    model.eval()
    val_loss_sum = 0.0
    eval_metrics_per_batch = {}

    if training_kwargs["metric_list"] is not None:
        for met in training_kwargs["metric_list"]:
            eval_metrics_per_batch[met] = 0.0

    with torch.no_grad():
        for val_batch in val_loader:
            val_seq = val_batch[data_column_kwargs["sequence_column"]].to(
                device, dtype=torch.long
            )
            val_label = val_batch[data_column_kwargs["label_column"]].to(
                device, dtype=torch.float32
            )

            scalar_meta, cat_meta = metadata_tensor_collector(
                val_batch, data_column_kwargs["model_features"], device
            )

            atom_loss = val_batch["mod_loss"].to(
                device, dtype=torch.float32
            )
            atom_gain = val_batch["mod_gain"].to(
                device, dtype=torch.float32
            )

            val_prediction = model(
                inputs={data_column_kwargs["sequence_column"]: val_seq, 'mod_loss': atom_loss, 'mod_gain': atom_gain},
                list_of_scalar_meta_tensors=scalar_meta,
                list_of_categorical_meta_tensors=cat_meta,
            )

            val_loss_sum += calc_loss(
                val_prediction, val_label, criterion, loss_percentile_excl_from_mean
            ).item()
            
            # TODO get predicted cs as single column
            predicted_dom = [int(torch.argmax(pred) + 1) for pred in val_prediction]
            dom_label = [int(torch.argmax(label) + 1) for label in val_batch['dominant_cs_vector']]
            # prepare inputs for Multiclass classification metrics
            actual_cs = torch.tensor(dom_label).to(device=device)  # true charge states
            pred_cs = torch.tensor(predicted_dom).to(device=device)        # predicted charge states

            # compute global classification metrics & add to metrics dict
            eval_metrics_per_batch = global_multiclass_classification_eval_metrices(
                outpath='', #OUTDIR / f"confusion_matrices/{model_name}{orig_dataset_name}{best_pxd_id}_confusion_matrix",
                predicted_label=pred_cs,
                actual_label=actual_cs, 
                global_eval_metrics=eval_metrics_per_batch,
                nr_of_charge_states=7,
                device=device,
            )

            # relative charge state
            '''if training_kwargs["metric_list"] is not None:
                eval_metrics_per_batch = apply_eval_metrics_batchwise(
                    predicted_label=val_prediction,
                    actual_label=val_label,
                    eval_metrics_per_batch=eval_metrics_per_batch,
                    device=device,
                )'''
            
    return val_loss_sum, eval_metrics_per_batch


def compute_epoch_metrics(
    train_loss_sum,
    val_loss_sum,
    train_loader_len,
    val_loader_len,
    eval_metrics_per_batch,
):
    """Aggregate per-batch sums into per-epoch averages and format keys to match prior behavior.
    Args:
        train_loss_sum (_type_): sum of training losses for the epoch
        val_loss_sum (_type_): sum of validation losses for the epoch
        train_loader_len (_type_): number of batches in the training loader
        val_loader_len (_type_): number of batches in the validation loader
        eval_metrics_per_batch (_type_): evaluation metrics accumulated over validation batches
    Returns:
        _type_: evaluation metrics for the epoch

    Author:
        Ayla Schröder
    """
    eval_metrics_per_epoch = {}
    eval_metrics_per_epoch["train_loss"] = train_loss_sum / train_loader_len
    eval_metrics_per_epoch["val_loss"] = val_loss_sum / val_loader_len

    # other metrics were accumulated over validation batches
    for key, val in eval_metrics_per_batch.items():
        eval_metrics_per_epoch[f"val_{key}"] = val / val_loader_len

    return eval_metrics_per_epoch