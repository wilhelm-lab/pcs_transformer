"""train, validate & test PyTorch Transformer-Encoder Precursor Charge State Predictor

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

# from codebase.plotting import plot_eval_metrics, plot_test_set_loss_distribution
from dlomix.constants import ALPHABET_NAIVE_MODS, ALPHABET_UNMOD, PTMS_ALPHABET
from dlomix.data.charge_state import ChargeStateDataset
from tqdm.auto import tqdm

from pcs_transformer import PrecursorChargeStateTransformerEncoder
from pcs_transformer.utils import (
    EarlyStopper,
    apply_eval_metrics_batchwise,
    calc_loss,
    initialize_loss_criterion,
    metadata_tensor_collector,
    model_summary_n_graph,
    test_model_n_report,
)


def train_n_validate(
    pcs_transformer_encoder,
    data,
    seq_col,
    charge_col,
    metadata_col_list,
    optimizer,
    criterion,
    number_of_epochs,
    log_freq,
    meta_integration_way,
    metric_list,
    loss_percentile_excl_from_mean,
    early_stopper_patience,
    early_stopper_min_delta,
    lr_scheduler,
    lr_scheduler_factor,
    lr_scheduler_patience,
    lr_scheduler_min_lr,
    lr_scheduler_base_lr,
    lr_scheduler_max_lr,
    lr_scheduler_step_size_up,
):
    # automatically logging gradients
    wandb.watch(pcs_transformer_encoder, criterion, log="all", log_freq=log_freq)

    # Learning rate scheduler  -  TODO try out other LR schedulers & try warm-up LR
    if lr_scheduler == "ReduceLROnPlateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=lr_scheduler_factor,
            patience=lr_scheduler_patience,
            min_lr=lr_scheduler_min_lr,
        )
    elif lr_scheduler == "CyclicLR":
        scheduler = optim.lr_scheduler.CyclicLR(
            optimizer,
            base_lr=lr_scheduler_base_lr,
            max_lr=lr_scheduler_max_lr,
            # step_size_up=math.ceil(len(data.tensor_train_data)/2),   # half the # of batches of an epoch (rounded up) LR increases
            step_size_up=lr_scheduler_step_size_up,
        )
    else:
        raise ValueError(
            f"{lr_scheduler} not supported. Use one of: ReduceLROnPlateau, CyclicLR"
        )

    # early stopper is evaluated on average validation loss after each epoch
    early_stopper = EarlyStopper(
        patience=early_stopper_patience, min_delta=early_stopper_min_delta
    )

    # tracks step counts across epochs & batches
    train_step_count = 0
    # track average eval. metrics per epoch
    eval_metrics_across_epochs = []

    # iterate through epochs, tqdm creates status bar
    for epoch in tqdm(range(number_of_epochs)):
        # mean values per batch are collected & later agg. per epoch
        eval_metrics_per_batch = {
            "val_loss": 0.0,
            "train_loss": 0.0,
        }
        if metric_list is not None:
            for met in metric_list:
                eval_metrics_per_batch[f"val_{met}"] = 0.0

        # train one epoch
        # ---------------
        pcs_transformer_encoder.train()  # set the TransformerEncoder instance to training mode

        # iterate over all training data batches
        for b_nr, batch in enumerate(data.tensor_train_data, start=1):
            train_seq = batch[seq_col]
            train_label = batch[charge_col]
            # prepare the data for the CUDA optimized model
            train_seq, train_label = train_seq.to(
                device, dtype=torch.long
            ), train_label.to(device, dtype=torch.float32)

            # extract the metadata tensors from batch via names in metadata_col_list
            (
                train_scalar_metadata_tensors,
                train_categorical_metadata_tensors,
                _,
            ) = metadata_tensor_collector(batch, metadata_col_list, device)

            optimizer.zero_grad()  # zero gradients

            # forward pass (The model goes through the batch of training data, performing its forward() function calculations)
            charge_prediction = pcs_transformer_encoder(
                src=train_seq,
                list_of_scalar_meta_tensors=train_scalar_metadata_tensors,
                list_of_categorical_meta_tensors=train_categorical_metadata_tensors,
                meta_integration_way=meta_integration_way,
            )
            # collect mean training loss per batch
            train_loss = calc_loss(
                charge_prediction,
                train_label,
                criterion,
                loss_percentile_excl_from_mean,
            )
            eval_metrics_per_batch["train_loss"] += train_loss.item()

            # backpropagation on the loss
            # If the loss tensor Q is non-scalar (i.e. its data has more than one element), the backward() function additionally requires specifying the gradient argument:
            # a tensor of matching type & shape to loss Q, that represents the gradient of the differentiated function w.r.t. self, i.e. dQ/dQ=1
            # https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html#gradients
            train_loss.backward(
                torch.ones_like(train_loss)  # tensor of the same shape, filled with 1s
            )

            # update the optimizer (gradient descent)
            optimizer.step()

            # Log training metrics also PER BATCH
            train_step_count += len(train_seq)
            # TODO do I wanna add something like accuracy?
            training_logging = {
                "epoch": epoch,
                "train_batch_nr": b_nr,
                "train_step": train_step_count,
                "train_loss_per_batch": train_loss.item(),  # mean training loss of all sequences per batch
            }
            if lr_scheduler == "CyclicLR":
                # LR adjusted after each training batch - thus also log batch-wise
                scheduler.step()
                training_logging["current_lr"] = scheduler.get_last_lr()[
                    0
                ]  # returns a list with 1 element, which is the same as the output of scheduler.optimizer.param_groups[0]["lr"]
            wandb.log(
                training_logging,
            )

        # validate once per epoch
        # -----------------------
        pcs_transformer_encoder.eval()  # Puts the transformer model in evaluation mode. This is important because it turns off certain behaviors like dropout that are only used during training.

        # Disables gradient computation, as we don't need to compute gradients during validation. This can reduce memory consumption and speed up computations.
        with torch.no_grad():
            # iterate through all validation data batches
            for val_batch in data.tensor_val_data:
                val_seq = val_batch[seq_col]
                val_label = val_batch[charge_col]
                # prepare the data for the CUDA optimized model
                val_seq, val_label = val_seq.to(device, dtype=torch.long), val_label.to(
                    device, dtype=torch.float32
                )

                # extract the metadata tensors from batch via names in metadata_col_list
                (
                    val_scalar_metadata_tensors,
                    val_categorical_metadata_tensors,
                    _,
                ) = metadata_tensor_collector(val_batch, metadata_col_list, device)

                # 2 D matrix batch size x charge vector size
                val_prediction = pcs_transformer_encoder(
                    src=val_seq,
                    list_of_scalar_meta_tensors=val_scalar_metadata_tensors,
                    list_of_categorical_meta_tensors=val_categorical_metadata_tensors,
                    meta_integration_way=meta_integration_way,
                )
                # collect mean validation loss per batch
                eval_metrics_per_batch["val_loss"] += calc_loss(
                    val_prediction, val_label, criterion, loss_percentile_excl_from_mean
                ).item()

                # calc & collect more eval metrics per batch
                if metric_list is not None:
                    eval_metrics_per_batch = apply_eval_metrics_batchwise(
                        predicted_label=val_prediction,
                        actual_label=val_label,
                        eval_metrics_per_batch=eval_metrics_per_batch,
                        metric_list=metric_list,
                        device=device,
                        split="val",
                    )

        # at the end of the epoch, once report average metrics across epoch (divide summed means by # of batches)
        # TODO could use a table for logging: https://docs.wandb.ai/guides/track/log/log-tables/
        # convert 1D tensor to numpy - first need to move to CPU: PyTorch tensors stored on a GPU (i.e., on CUDA) are not directly compatible with NumPy
        eval_metrics_per_epoch = {
            key: val / len(data.tensor_val_data)
            if "val" in key
            else val / len(data.tensor_train_data)
            for key, val in eval_metrics_per_batch.items()
        }
        eval_metrics_per_epoch["epoch"] = epoch

        if lr_scheduler == "ReduceLROnPlateau":
            # Learning rate adjusted based on behaviour of validation loss - once per epoch
            scheduler.step(eval_metrics_per_epoch["val_loss"])
            eval_metrics_per_epoch["current_lr"] = scheduler.optimizer.param_groups[0][
                "lr"
            ]
        wandb.log(eval_metrics_per_epoch)

        # store averaged eval metrics, to also save localy
        eval_metrics_across_epochs.append(eval_metrics_per_epoch)

        # early_stopper checks if validation loss is still decreasing, otherwise stop training
        if early_stopper.early_stop(
            eval_metrics_per_epoch["val_loss"], pcs_transformer_encoder
        ):
            break

    # Restore the best model (tracked in early_stopper)
    best_model_state = early_stopper.best_model_state
    if best_model_state is not None:
        pcs_transformer_encoder.load_state_dict(best_model_state)

    return pcs_transformer_encoder, eval_metrics_across_epochs


def train_val_test_pipeline(hyperparameters):
    """wandb training, validation & testing pipeline

    taken (& adjusted) from https://docs.wandb.ai/tutorials/pytorch

    Args:
        hyperparameters (_type_): _description_

    Returns:
        _type_: _description_
    """

    # initialize tracking
    with wandb.init(
        **hyperparameters["wandb"],
        config=hyperparameters,  # track all parameters
    ):
        # access all hyperparameters through wandb.config, so logging matches execution!
        config = wandb.config

        # get & prep data
        # data contains torch dataloaders for train, val (& test) - incl. metadata, ChargeStateDataset can't handle Paths
        data = ChargeStateDataset(**config.data, **config.shared_of_data_n_model)

        # extract the metadata tensors & their dimensions from first batch - used for model summary & for model initialization
        tmp_batch = next(iter(data.tensor_train_data))
        (
            tmp_train_scalar_metadata_vectors,
            tmp_train_categorical_metadata_vectors,
            categorical_meta_nr_cat,
        ) = metadata_tensor_collector(
            tmp_batch, config.shared_of_data_n_model["model_features"], device
        )

        # initialize a transformer-encoder instance, includes embedding, positional encoding,
        # several encoder layers & meta data encoding
        pcs_transformer_encoder = PrecursorChargeStateTransformerEncoder(
            **config.model,
            **config.shared_of_data_n_model,
            scalar_meta_features_count=len(tmp_train_scalar_metadata_vectors),
            categorical_meta_feat_nr_cat=categorical_meta_nr_cat,
        )
        pcs_transformer_encoder.to(device)  # send the model to device

        # print out model summary
        # Size of each input data dimension (via input_size), or example input (via input_data) | for cs model, use input_data
        if config.shared_of_data_n_model["model_features"] is None:
            tmp_input_data = (
                tmp_batch[config.data["sequence_column"]].to(device),
            )  # first input to model forward call: 1 batch of encoded seq.
        else:
            tmp_input_data = [
                tmp_batch[config.data["sequence_column"]].to(
                    device
                ),  # first input to model forward call: 1 batch of encoded seq.
                # second  & third input to model forward call: lists of scalar & categorical 1D metadata features; generating method already sends them to device
                tmp_train_scalar_metadata_vectors,
                tmp_train_categorical_metadata_vectors,
                config.training[
                    "meta_integration_way"
                ],  # last parameter to model forward call: how to integrate metadata
            ]

        print(
            "packed into tmp_input_data list:",
            tmp_input_data,
        )

        model_summary_n_graph(
            pcs_transformer_encoder,
            tmp_input_data,
            config.general["output_dir"],
        )

        # initialize loss criterion (either of choice or default per model flavour)
        if config.training["loss_percentile_excl_from_mean"] is not None:
            print(
                f"Loss criterion for training & validation will be initialized with reduction='none' to ignore the {config.training['loss_percentile_excl_from_mean']} percentile worst predictions in the mean loss calculation per batch."
            )
        criterion = initialize_loss_criterion(
            loss_name=config.training["loss_method"]
            if "loss_method" in config.training.keys()
            else None,
            loss_reduction="none"
            if config.training["loss_percentile_excl_from_mean"]
            else "mean",  # for training & validation, mean per batch
            model_flavour=config.model["model_flavour"],
        )

        # initialize optimizer
        optimizer = optim.Adam(pcs_transformer_encoder.parameters(), **config.optimizer)

        # training & validation
        pcs_transformer_encoder, eval_metrics_across_epochs = train_n_validate(
            pcs_transformer_encoder=pcs_transformer_encoder,
            data=data,  # this contains train & val dataloaders incl. metadata
            seq_col=config.data["sequence_column"],
            charge_col=config.data["label_column"],
            metadata_col_list=config.shared_of_data_n_model["model_features"],
            optimizer=optimizer,
            criterion=criterion,
            **config.training,
        )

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

        # # model ONNX export & save to wandb
        # torch.onnx.export(
        #     pcs_transformer_encoder,
        #     tmp_input_data,  # dummy input
        #     Path(config.general["output_dir"]) / "trained_pcs_model.onnx",
        #     opset_version=20,  # higher operator set versions "may remove unnecessary details" (info from wandb support)
        # )
        # wandb.save(Path(config.general["output_dir"]) / "trained_pcs_model.onnx")

        # model inference on test set
        criterion_test = initialize_loss_criterion(
            loss_name=config.training["loss_method"]
            if "loss_method" in config.training.keys()
            else None,
            loss_reduction="none",  # for testing keep info per sequence separate
            model_flavour=config.model["model_flavour"],
        )

        if "test_data_source" not in config.data:
            print("no test split data available - skipping testing step")
        else:
            test_predictions_n_eval_per_seq = test_model_n_report(
                pcs_transformer_encoder=pcs_transformer_encoder,
                hugg_dataset=data,
                device=device,
                criterion=criterion_test,
                seq_column=config.data["sequence_column"],
                label_column=config.data["label_column"],
                meta_feature_names=config.shared_of_data_n_model["model_features"],
                meta_integration_way=config.training["meta_integration_way"],
                metric_list=config.training["metric_list"],
            )
            # log mean & median of all test metrics & loss
            mean_logging = {}
            for metric in config.training["metric_list"]:
                mean_logging[f"test_{metric}_mean"] = np.mean(
                    test_predictions_n_eval_per_seq[f"test_{metric}"]
                )
                mean_logging[f"test_{metric}_median"] = np.median(
                    test_predictions_n_eval_per_seq[f"test_{metric}"]
                )
            mean_logging["test_loss_mean"] = np.mean(
                test_predictions_n_eval_per_seq["test_loss"]
            )
            mean_logging["test_loss_median"] = np.median(
                test_predictions_n_eval_per_seq["test_loss"]
            )
            wandb.log(mean_logging)

            test_predictions_df = pd.DataFrame(test_predictions_n_eval_per_seq)
            test_predictions_df.to_parquet(
                Path(config.general["output_dir"])
                / f"{config.general['model_name']}_test_set_predictions_n_losses.parquet"
            )

            # plot_test_set_loss_distribution(
            #     model_name=config.general["model_name"],
            #     outdir=Path(config.general["output_dir"]),
            #     model_flavour=config.model["model_flavour"],
            #     test_predictions_df=test_predictions_df,
            # )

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

    if config["shared_of_data_n_model"]["model_features"] == "None":
        config["shared_of_data_n_model"]["model_features"] = None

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

    # save updated version of config as a copy
    file = open(Path(config["general"]["output_dir"]) / f"config_updated.yaml", "w")
    yaml.dump(config, file)
    file.close()

    # actual model training, validation & testing
    train_val_test_pipeline(hyperparameters=config)
