"""train & validate PyTorch Transformer-Encoder Precursor Charge State Predictor

uses dataset class of dlomix

Author: Ayla Schröder
"""

import os

os.environ["DLOMIX_BACKEND"] = "pytorch"

import argparse
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import wandb
import yaml
import pickle
import re
from dlomix.constants import ALPHABET_NAIVE_MODS, ALPHABET_UNMOD, PTMS_ALPHABET
from dlomix.data.charge_state import ChargeStateDataset
from tqdm.auto import tqdm

from model import PrecursorChargeStateTransformerEncoder
from utils import (
    EarlyStopper,
    apply_eval_metrics_batchwise,
    global_multiclass_classification_eval_metrices,
    calc_loss,
    initialize_loss_criterion,
    metadata_tensor_collector,
    model_summary_n_graph,
)

available_lr_scheduler = {
    "ReduceLROnPlateau": optim.lr_scheduler.ReduceLROnPlateau,
    "CyclicLR": optim.lr_scheduler.CyclicLR,
}


def _init_scheduler(optimizer, training_kwargs):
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
    wandb.log(training_logging)


def _train_one_epoch(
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
            device, dtype=torch.long
        )
        train_label = batch[data_column_kwargs["label_column"]].to(
            device, dtype=torch.float32
        )
        # TODO add argument data_column_kwargs for those too
        atom_loss = batch["mod_loss"].to(
            device, dtype=torch.float32
        )
        atom_gain = batch["mod_gain"].to(
            device, dtype=torch.float32
        )
        scalar_meta, cat_meta = metadata_tensor_collector(
            batch, data_column_kwargs["model_features"], device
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

        _log_training_batch(
            epoch=wandb.run.step if wandb.run is not None else 0,
            b_nr=b_nr,
            train_seq_len=train_step_count,
            train_loss_item=train_loss.item(),
            scheduler=scheduler,
            training_kwargs=training_kwargs,
        )

    return train_loss_sum, train_step_count


def _validate_one_epoch(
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
            # TODO add data_column_kwargs for those too
            atom_loss = val_batch["mod_loss"].to(
                device, dtype=torch.float32
            )
            atom_gain = val_batch["mod_gain"].to(
                device, dtype=torch.float32
            )

            scalar_meta, cat_meta = metadata_tensor_collector(
                val_batch, data_column_kwargs["model_features"], device
            )

            val_prediction = model(
                inputs={data_column_kwargs["sequence_column"]: val_seq, 'mod_loss': atom_loss, 'mod_gain': atom_gain},
                list_of_scalar_meta_tensors=scalar_meta,
                list_of_categorical_meta_tensors=cat_meta,
            )

            val_loss_sum += calc_loss(
                val_prediction, val_label, criterion, loss_percentile_excl_from_mean
            ).item()

            # compute global classification metrics
            eval_metrics_per_batch = {}
            for metric in training_kwargs["metric_list"]:
                eval_metrics_per_batch[metric] = 0.0
            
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

            '''if training_kwargs["metric_list"] is not None:
                for predicted_label, actual_label in zip(val_prediction, val_label):
                    eval_metrics_per_batch = global_multiclass_classification_eval_metrices(
                        predicted_label=val_prediction,
                        actual_label=val_label,
                        eval_metrics_per_batch=eval_metrics_per_batch,
                        device=device,
                    )'''

    return val_loss_sum, eval_metrics_per_batch


def _compute_epoch_metrics(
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


def _get_data(config, device):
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
    data = ChargeStateDataset(
        **config.data,
        **config.shared_of_data_n_training,
        **config.shared_of_data_n_model,
    )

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


def train_val_pipeline(hyperparameters):
    """wandb training & validation pipeline

    taken (& adjusted) from https://docs.wandb.ai/tutorials/pytorch

    Args:
        hyperparameters (_type_): _description_

    Returns:
        _type_: _description_

    Author:
        Ayla Schröder
    """

    # initialize tracking
    with wandb.init(
        **hyperparameters["wandb"],
        config=hyperparameters,  # track all parameters
    ):
        # access all hyperparameters through wandb.config, so logging matches execution!
        config = wandb.config

        # initialize charge dataset class and create example data
        data, tmp_input_data = _get_data(config, device)

        # initialize a transformer-encoder instance
        pcs_transformer_encoder = PrecursorChargeStateTransformerEncoder(
            **config.model,
            **config.shared_of_data_n_model,
        )
        pcs_transformer_encoder.to(device)  # send the model to device

        # create model summary table & model graph (needs example data) -> only if no PTMs used
        if not config['model']['use_ptms_for_prediction'] or config['model']['use_ptms_for_prediction'] is None:
            model_summary_n_graph(
                pcs_transformer_encoder,
                tmp_input_data,
                config.general["output_dir"],
            )

        # initialize loss criterion (either of choice or default per model flavour)
        if config.loss["loss_percentile_excl_from_mean"] is not None:
            print(
                f"Loss criterion for training & validation will be initialized with reduction='none' to ignore the {config.loss['loss_percentile_excl_from_mean']} percentile worst predictions in the mean loss calculation per batch."
            )
        # TODO improve code: get the loss_params & add reduction="none" if not already in it
        criterion = initialize_loss_criterion(
            loss_name=config.loss["loss_method"]
            if "loss_method" in config.loss
            else None,
            loss_params=config.loss["loss_params"],
            model_flavour=config.model["model_flavour"],
        )

        # initialize optimizer
        optimizer = optim.Adam(pcs_transformer_encoder.parameters(), **config.optimizer)

        # training & validation
        scheduler = _init_scheduler(optimizer, config.training)
        early_stopper = EarlyStopper(**config.training["early_stopper"])
        wandb.watch(pcs_transformer_encoder, log="all")
        train_step_count = 0
        eval_metrics_across_epochs = []

        for epoch in tqdm(range(config.training["number_of_epochs"])):
            # Train
            train_loss_sum, train_step_count = _train_one_epoch(
                model=pcs_transformer_encoder,
                train_loader=data.tensor_train_data,
                data_column_kwargs=config.shared_of_data_n_training,
                optimizer=optimizer,
                criterion=criterion,
                loss_percentile_excl_from_mean=config.loss[
                    "loss_percentile_excl_from_mean"
                ],
                scheduler=scheduler,
                training_kwargs=config.training,
                device=device,
                train_step_count_start=train_step_count,
            )
            # Validate
            val_loss_sum, eval_metrics_per_batch = _validate_one_epoch(
                model=pcs_transformer_encoder,
                val_loader=data.tensor_val_data,
                data_column_kwargs=config.shared_of_data_n_training,
                criterion=criterion,
                loss_percentile_excl_from_mean=config.loss[
                    "loss_percentile_excl_from_mean"
                ],
                training_kwargs=config.training,
                device=device,
            )
            # Aggregate metrics
            eval_metrics_per_epoch = _compute_epoch_metrics(
                train_loss_sum,
                val_loss_sum,
                train_loader_len=len(data.tensor_train_data),
                val_loader_len=len(data.tensor_val_data),
                eval_metrics_per_batch=eval_metrics_per_batch,
            )
            eval_metrics_per_epoch["epoch"] = epoch

            # Scheduler step for ReduceLROnPlateau
            if config.training["lr_scheduler"] == "ReduceLROnPlateau":
                scheduler.step(eval_metrics_per_epoch["val_loss"])
                eval_metrics_per_epoch["current_lr"] = scheduler.optimizer.param_groups[
                    0
                ]["lr"]

            wandb.log(eval_metrics_per_epoch)
            eval_metrics_across_epochs.append(eval_metrics_per_epoch)

            if early_stopper.early_stop(
                eval_metrics_per_epoch["val_loss"], pcs_transformer_encoder
            ):
                break
        
        # restore best model if available
        best_model_state = early_stopper.best_model_state
        if best_model_state is not None:
            pcs_transformer_encoder.load_state_dict(best_model_state)

        # save the eval metrics (csv cause 1 row per epoch)
        eval_metrics_df = pd.DataFrame(eval_metrics_across_epochs)
        eval_metrics_df.to_csv(Path(config.general["output_dir"]) / "eval_metrics.csv")
        # plot_eval_metrics(
        #     eval_metrics_df=eval_metrics_df, outdir=Path(config.general["output_dir"])
        # )

        # save the models state_dict (contains all the weights and biases of the model) - recommended approach:
        torch.save(
            pcs_transformer_encoder.state_dict(),
            Path(config.general["output_dir"]) / "trained_pcs_model_state_dict.pt",
        )

        wandb.finish()
        if wandb.run is not None:
            shutil.rmtree(wandb.run.dir)  # Delete the local W&B run directory

def additional_modifications_to_alphabet(PTMS_ALPHABET):

    # add modifications that are important but not present in PTMS_ALPHABET
    PTMS_ALPHABET["C[UNIMOD:6]"] = 57
    PTMS_ALPHABET["[UNIMOD:27]-"] = 58
    PTMS_ALPHABET["[UNIMOD:28]-"] = 59
    PTMS_ALPHABET["[UNIMOD:36]-"] = 60

    # add all possible substitutions from one amino acid to other amino acid
    with open('/cmnfs/home/students/a.seitz/data/saved_gained_atoms.pkl', 'rb') as file:
        gained_atoms = pickle.load(file)
    subs = pd.read_csv('/cmnfs/home/students/a.seitz/data/aa_substitutions_list.csv')

    for unimod in gained_atoms.keys():
        if unimod in PTMS_ALPHABET.keys():
            continue
        if len(re.findall('UNIMOD:', unimod)) == 1:
            unimod_id = int(re.sub(r'\w?\[UNIMOD:', '', unimod)[:-1])
            if unimod_id not in list(subs['record_id']):
                print(f'Not needed: {unimod}')
                continue
            orig_aa = subs.loc[subs['record_id'] == unimod_id, 'to_aa'].item()
            encoded_number = PTMS_ALPHABET[orig_aa]
        else:
            wo_mod = re.sub(r'\[UNIMOD:\d{1,4}\]$', '', unimod)
            unimod_id = int(re.sub(r'\w?\[UNIMOD:', '', wo_mod)[:-1])
            if unimod_id not in list(subs['record_id']):
                print(f'Not needed: {unimod}')
                continue
            orig_aa = subs.loc[subs['record_id'] == unimod_id, 'to_aa'].item()
            mod = re.findall(r'\[UNIMOD:\d{1,4}\]$', unimod)[0]
            encoded_number = PTMS_ALPHABET[f'{orig_aa}{mod}']
        PTMS_ALPHABET[unimod] = encoded_number
    return PTMS_ALPHABET


if __name__ == "__main__":
    # global scope
    global verbose

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config_path")
    args = parser.parse_args()
    config_path = args.config_path

    # Ensure deterministic behavior of all components, that use random number generators
    # (partially under the hood, e.g., weight initialization, random shuffling of data, stochastic optimizers)
    torch.backends.cudnn.deterministic = True
    random.seed(hash("setting random seeds") % 2**32 - 1)
    np.random.seed(hash("improves reproducibility") % 2**32 - 1)
    torch.manual_seed(hash("by removing stochasticity") % 2**32 - 1)
    torch.cuda.manual_seed_all(hash("so runs are repeatable") % 2**32 - 1)

    # Device configuration
    print(
        "GPU available:", torch.cuda.is_available()
    )  # Should return True if CUDA is available
    if torch.cuda.is_available():
        print(
            "available GPU name", torch.cuda.get_device_name(0)
        )  # Should return the name of the GPU
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device used for this run: {device}")

    # tracking
    wandb.login()

    # load config
    with open(config_path, "r", encoding="utf-8") as stream:
        try:
            config = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            print(exc)

    # set global variable
    verbose = config["general"]["verbose"]

    # adjust & update / typecast config parameters
    # --------------------------------------------
    # Paths are transformed back to str when passing config through wandb :/

    # the following "general" params are added for later tracking & reconstruction purposes
    config["general"]["script_path"] = Path(__file__)

    if config["shared_of_data_n_training"]["model_features"] == "None":
        config["shared_of_data_n_training"]["model_features"] = None

    if config["model"]["categorical_meta_feat_nr_cat"] == "None":
        config["model"]["categorical_meta_feat_nr_cat"] = None

    if config["model"]["meta_integration_way"] == "None":
        config["model"]["meta_integration_way"] = None

    vocab_param = config["shared_of_data_n_model"]["alphabet"]
    if vocab_param == "PTMS_ALPHABET":
        PTMS_ALPHABET = additional_modifications_to_alphabet(PTMS_ALPHABET)
        config["shared_of_data_n_model"][
            "alphabet"
        ] = PTMS_ALPHABET  # the dlomix constant
    elif vocab_param == "ALPHABET_UNMOD":
        config["shared_of_data_n_model"][
            "alphabet"
        ] = ALPHABET_UNMOD  # the dlomix constant
    elif vocab_param == "ALPHABET_NAIVE_MODS":
        config["shared_of_data_n_model"][
            "alphabet"
        ] = ALPHABET_NAIVE_MODS  # the dlomix constant
    elif vocab_param.isinstance(dict):
        # self-defined alphabet provided --> dict can stay as it is, but print to make sure user knows
        print(f"self-defined alphabet provided: {vocab_param}")
    else:
        raise ValueError(
            f"can't handle provided value for parameter shared_of_data_n_model > alphabet {vocab_param}"
        )

    config["optimizer"]["betas"] = tuple(config["optimizer"]["betas"])

    if config["training"]["metric_list"] == "None":
        config["training"]["metric_list"] = None

    # save updated version of config as a copy
    file = open(Path(config["general"]["output_dir"]) / f"config_updated.yaml", "w")
    yaml.dump(config, file)
    file.close()

    # actual model training & validation
    train_val_pipeline(hyperparameters=config)
