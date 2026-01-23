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
from dlomix.constants import ALPHABET_NAIVE_MODS, ALPHABET_UNMOD, PTMS_ALPHABET
from tqdm.auto import tqdm

from pcs_transformer import PrecursorChargeStateTransformerEncoder
from pcs_transformer.utils import (
    EarlyStopper,
    compute_epoch_metrics,
    get_data,
    initialize_loss_criterion,
    initialize_lr_scheduler,
    model_summary_n_graph,
    save_checkpoint,
    train_one_epoch,
    validate_one_epoch,
)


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
        data, tmp_input_data = get_data(config, device)

        # initialize a transformer-encoder instance
        pcs_transformer_encoder = PrecursorChargeStateTransformerEncoder(
            **config.model,
            **config.shared_of_data_n_model,
        )
        pcs_transformer_encoder.to(device)  # send the model to device

        # create model summary table & model graph (needs example data)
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
        scheduler = initialize_lr_scheduler(optimizer, config.training)
        early_stopper = EarlyStopper(**config.training["early_stopper"])
        wandb.watch(pcs_transformer_encoder, log="all")
        train_step_count = 0
        eval_metrics_across_epochs = []
        trimmed_rows = []

        for epoch in tqdm(range(config.training["number_of_epochs"])):
            # Train
            train_loss_sum, train_step_count, trimmed_train = train_one_epoch(
                model=pcs_transformer_encoder,
                train_loader=data.tensor_train_data,
                data_column_kwargs=config.shared_of_data_n_training,
                optimizer=optimizer,
                criterion=criterion,
                loss_percentile_excl_from_mean=config.loss[
                    "loss_percentile_excl_from_mean"
                ],
                multimodal_weighting=config.loss["multimodal_weighting"],
                scheduler=scheduler,
                training_kwargs=config.training,
                device=device,
                train_step_count_start=train_step_count,
                return_trimmed=config.loss["return_trimmed"],
            )
            if trimmed_train is not None:
                n = trimmed_train["loss"].shape[0]
                for i in range(n):
                    trimmed_rows.append(
                        {
                            "split": "train",
                            "epoch": epoch,
                            "batch_nr": trimmed_train["batch_nr"],
                            "prediction": trimmed_train["prediction"][i].tolist(),
                            "label": trimmed_train["label"][i].tolist(),
                            "loss": float(trimmed_train["loss"][i].item()),
                            "sequence": (
                                trimmed_train["sequence"][i].tolist()
                                if trimmed_train["sequence"] is not None
                                else None
                            ),
                        }
                    )

            # Validate
            val_loss_sum, eval_metrics_per_batch, trimmed_val = validate_one_epoch(
                model=pcs_transformer_encoder,
                val_loader=data.tensor_val_data,
                data_column_kwargs=config.shared_of_data_n_training,
                criterion=criterion,
                loss_percentile_excl_from_mean=config.loss[
                    "loss_percentile_excl_from_mean"
                ],
                multimodal_weighting=config.loss["multimodal_weighting"],
                training_kwargs=config.training,
                device=device,
                return_trimmed=config.loss["return_trimmed"],
            )
            if trimmed_val is not None:
                n = trimmed_val["loss"].shape[0]
                for i in range(n):
                    trimmed_rows.append(
                        {
                            "split": "val",
                            "epoch": epoch,
                            "batch_nr": trimmed_val["batch_nr"],
                            "prediction": trimmed_val["prediction"][i].tolist(),
                            "label": trimmed_val["label"][i].tolist(),
                            "loss": float(trimmed_val["loss"][i].item()),
                            "sequence": (
                                trimmed_val["sequence"][i].tolist()
                                if trimmed_val["sequence"] is not None
                                else None
                            ),
                        }
                    )

            # Aggregate metrics
            eval_metrics_per_epoch = compute_epoch_metrics(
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
                validation_loss=eval_metrics_per_epoch["val_loss"],
                model=pcs_transformer_encoder,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                path=Path(config.general["output_dir"]),
            ):
                break

            # rolling checkpoint saving per epoch
            save_checkpoint(
                path=Path(config.general["output_dir"]) / "checkpoint.pt",
                model=pcs_transformer_encoder,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
            )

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

        # save trimmed samples info if any
        if len(trimmed_rows) > 0:
            trimmed_df = pd.DataFrame(trimmed_rows)
            trimmed_df.to_parquet(
                Path(config.general["output_dir"]) / "trimmed_cases.parquet",
                index=False,
            )

        # save the models state_dict (contains all the weights and biases of the model) - recommended approach:
        torch.save(
            pcs_transformer_encoder.state_dict(),
            Path(config.general["output_dir"]) / "trained_pcs_model_state_dict.pt",
        )

        wandb.finish()
        if wandb.run is not None:
            shutil.rmtree(wandb.run.dir)  # Delete the local W&B run directory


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

    if (
        "normalization" in config["loss"]["loss_params"]
        and config["loss"]["loss_params"]["normalization"] == "None"
    ):
        config["loss"]["loss_params"]["normalization"] = None

    if config["loss"]["loss_percentile_excl_from_mean"] == "None":
        config["loss"]["loss_percentile_excl_from_mean"] = None
    else:
        config["loss"]["loss_percentile_excl_from_mean"] = float(
            config["loss"]["loss_percentile_excl_from_mean"]
        )

    # save updated version of config as a copy
    file = open(Path(config["general"]["output_dir"]) / f"config_updated.yaml", "w")
    yaml.dump(config, file)
    file.close()

    # actual model training & validation
    train_val_pipeline(hyperparameters=config)
