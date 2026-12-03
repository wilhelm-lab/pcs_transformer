"""train & validate PyTorch Transformer-Encoder Precursor Charge State Predictor

uses dataset class of dlomix

Author: Ayla Schröder
"""

import os

os.environ["DLOMIX_BACKEND"] = "pytorch"

import argparse
import shutil
from pathlib import Path

import pandas as pd
import torch
import torch.optim as optim
import wandb
import yaml
from tqdm.auto import tqdm

from pcs_transformer import PrecursorChargeStateTransformerEncoder
from pcs_transformer.utils import (
    CSD_MONITOR_KEY,
    DEFAULT_SEED,
    EarlyStopper,
    get_data,
    initialize_loss_criterion,
    initialize_lr_scheduler,
    initialize_lr_warmup,
    load_n_parse_config,
    model_summary_n_graph,
    save_checkpoint,
    save_known_pids,
    save_known_rids,
    set_seed,
    train_one_epoch,
    validate_one_epoch,
    validate_one_epoch_dom_cs,
)


def train_val_pipeline(hyperparameters):
    """Training & validation of 1 model, tracked w/ wandb (adjusted from https://docs.wandb.ai/tutorials/pytorch).

    Trains until early stopping or number_of_epochs, saves checkpoints, the best model state & its metrics to the
    output dir of the config.

    Args:
        hyperparameters (dict): parsed config (see load_n_parse_config()), also logged to wandb

    Author:
        Ayla Schröder
    """

    # initialize tracking
    with wandb.init(
        **hyperparameters["wandb"],
        config=hyperparameters,  # track all parameters
    ) as run:
        # access all hyperparameters through wandb.config, so logging matches execution!
        config = wandb.config

        # initialize charge dataset class and create example data
        data, tmp_input_data = get_data(config, device)

        # alphabet learned by dlomix on train & val -> model vocabulary + config for later inference
        if config.shared_of_data_n_model["alphabet"] is None:
            hyperparameters["shared_of_data_n_model"]["alphabet"] = dict(data.extended_alphabet)
            config.update(
                {"shared_of_data_n_model": hyperparameters["shared_of_data_n_model"]},
                allow_val_change=True,
            )  # so wandb logs the real alphabet
            with open(Path(config.general["output_dir"]) / "config_updated.yaml", "w") as f:
                yaml.dump(hyperparameters, f)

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
        # loss trimming & sample weighting (multi-CS weight / gradual multimodal weighting) need the per-sample losses
        # (reduction="none")
        loss_params = dict(config.loss["loss_params"])
        # parsed & checked by config_utils.resolve_multi_cs_weight()
        multi_cs_weight = config.loss.get("multi_cs_weight", 1.0)
        # (multi_cs_weight = 1: no weighting, also w/ multimodal_weighting)
        if config.loss["loss_percentile_excl_from_mean"] is not None or multi_cs_weight != 1:
            if loss_params.get("reduction", "none") != "none":
                print(f"loss_params: reduction={loss_params['reduction']!r} replaced by 'none' (trimming / weighting)")
            loss_params["reduction"] = "none"
            print(
                f"""Loss criterion for training & validation is initialized with reduction='none' (loss trimming:
                {config.loss["loss_percentile_excl_from_mean"]} percentile worst predictions excluded from the mean,
                multimodal weighting: {config.loss.get("multimodal_weighting", False)}, multi-CS weight:
                {multi_cs_weight})."""
            )
        # CSD: the loss gets the output normalization of the model (also used for validation, inference & calibration)
        criterion = initialize_loss_criterion(
            loss_name=config.loss["loss_method"] if "loss_method" in config.loss else None,
            loss_params=loss_params,
            model_flavour=config.model["model_flavour"],
            output_normalization=pcs_transformer_encoder.output_normalization,
        )

        # initialize optimizer
        optimizer = optim.Adam(pcs_transformer_encoder.parameters(), **config.optimizer)

        # training & validation: the monitored validation metric controls the early stopper & ReduceLROnPlateau
        # dominant CS: validation w/o trimming, the MCC across the whole validation set (higher = better)
        # CSD (relative): the loss-independent score CSD_MONITOR_KEY = 1/2 * (RPS_single-CS + RPS_multi-CS) (lower =
        # better), the same for every loss
        # other flavours: the untrimmed validation loss (lower = better)
        is_dom_cs = config.model["model_flavour"] == "dominant"
        is_csd = config.model["model_flavour"] == "relative"
        if is_dom_cs:
            monitored_metric, mode = "dom_cs_mcc", "max"
        elif is_csd:
            monitored_metric, mode = CSD_MONITOR_KEY, "min"
        else:
            monitored_metric, mode = "val_loss_untrimmed", "min"
        print(f"monitored validation metric (early stopper & ReduceLROnPlateau): {monitored_metric} ({mode})")
        scheduler = initialize_lr_scheduler(optimizer, config.training, mode=mode)
        warmup = initialize_lr_warmup(optimizer, config.training, steps_per_epoch=len(data.tensor_train_data))
        early_stopper = EarlyStopper(**{**config.training["early_stopper"], "mode": mode})
        wandb.watch(pcs_transformer_encoder, log="all")
        train_step_count = 0
        eval_metrics_across_epochs = []
        trimmed_dir = Path(config.general["output_dir"]) / "trimmed_cases"

        def save_trimmed(trimmed, split, epoch):
            """write the trimmed samples of one epoch right away"""
            if trimmed is None:
                return

            trimmed_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {
                    "batch_nr": trimmed["batch_nr"].numpy(),
                    "prediction": list(trimmed["prediction"].numpy()),
                    "label": list(trimmed["label"].numpy()),
                    "loss": trimmed["loss"].numpy(),
                    "sequence": list(trimmed["sequence"].numpy()) if trimmed["sequence"] is not None else None,
                }
            ).to_parquet(trimmed_dir / f"{split}_split_epoch{epoch}.parquet", index=False)

        # optional in the config, no trimmed samples are collected/saved if missing
        return_trimmed = config.loss.get("return_trimmed", False)

        for epoch in tqdm(range(config.training["number_of_epochs"])):
            # Train
            train_loss_sum, train_step_count, trimmed_train = train_one_epoch(
                model=pcs_transformer_encoder,
                train_loader=data.tensor_train_data,
                data_column_kwargs=config.shared_of_data_n_training,
                optimizer=optimizer,
                criterion=criterion,
                loss_percentile_excl_from_mean=config.loss["loss_percentile_excl_from_mean"],
                multimodal_weighting=config.loss.get("multimodal_weighting", False),
                scheduler=scheduler,
                training_kwargs=config.training,
                device=device,
                train_step_count_start=train_step_count,
                return_trimmed=return_trimmed,
                warmup=warmup,
                multi_cs_weight=multi_cs_weight,
            )
            save_trimmed(trimmed_train, "train", epoch)

            # per-batch sums -> per-epoch averages
            eval_metrics_per_epoch = {"train_loss": train_loss_sum / len(data.tensor_train_data)}

            # Validate
            if is_dom_cs:
                # w/o trimming, every metric calculated once across the whole validation set
                eval_metrics_per_epoch.update(
                    validate_one_epoch_dom_cs(
                        model=pcs_transformer_encoder,
                        val_loader=data.tensor_val_data,
                        data_column_kwargs=config.shared_of_data_n_training,
                        criterion=criterion,
                        device=device,
                        num_charges=config.model["num_charges"],
                    )
                )
            else:
                # loss & every metric calculated once across the whole validation set
                val_metrics, trimmed_val = validate_one_epoch(
                    model=pcs_transformer_encoder,
                    val_loader=data.tensor_val_data,
                    data_column_kwargs=config.shared_of_data_n_training,
                    criterion=criterion,
                    loss_percentile_excl_from_mean=config.loss["loss_percentile_excl_from_mean"],
                    multimodal_weighting=config.loss.get("multimodal_weighting", False),
                    device=device,
                    num_charges=config.model["num_charges"],
                    # the CSD evaluation metrics (& the CSD monitor score) need CSD labels
                    csd_eval_metrics=is_csd,
                    return_trimmed=return_trimmed,
                    multi_cs_weight=multi_cs_weight,
                )
                save_trimmed(trimmed_val, "val", epoch)
                eval_metrics_per_epoch.update(val_metrics)
            eval_metrics_per_epoch["epoch"] = epoch

            # Scheduler step for ReduceLROnPlateau, after the warmup (CyclicLR is stepped per batch)
            if config.training["lr_scheduler"] == "ReduceLROnPlateau" and (warmup is None or not warmup.active):
                scheduler.step(eval_metrics_per_epoch[monitored_metric])
            eval_metrics_per_epoch["current_lr"] = optimizer.param_groups[0]["lr"]

            wandb.log(eval_metrics_per_epoch)
            eval_metrics_across_epochs.append(eval_metrics_per_epoch)

            # rolling checkpoint saving per epoch, before the early stopping check so the last epoch is saved, too
            save_checkpoint(
                path=Path(config.general["output_dir"]) / "checkpoint.pt",
                model=pcs_transformer_encoder,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
            )

            if early_stopper.early_stop(
                validation_metric=eval_metrics_per_epoch[monitored_metric],
                model=pcs_transformer_encoder,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                path=Path(config.general["output_dir"]),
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

        # run.dir is the "files" subfolder of the local W&B run directory; only available before finishing the run
        local_run_dir = Path(run.dir).parent
        keep_local_run_dir = run.offline  # offline runs still need it for "wandb sync"
        wandb.finish()
        if not keep_local_run_dir:
            shutil.rmtree(local_run_dir, ignore_errors=True)  # Delete the local W&B run directory


if __name__ == "__main__":
    # global scope
    global verbose

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config_path")
    args = parser.parse_args()
    config_path = args.config_path

    # Device configuration
    print("GPU available:", torch.cuda.is_available())  # Should return True if CUDA is available
    if torch.cuda.is_available():
        print("available GPU name", torch.cuda.get_device_name(0))  # Should return the name of the GPU
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device used for this run: {device}")

    # tracking
    wandb.login()

    config = load_n_parse_config(config_path)

    # set global variable
    verbose = config["general"]["verbose"]

    # same seed for every run, unless set in the config; written to config_updated.yaml
    set_seed(config["training"].setdefault("seed", DEFAULT_SEED))

    # save updated version of config as a copy
    file = open(Path(config["general"]["output_dir"]) / "config_updated.yaml", "w")
    yaml.dump(config, file)
    file.close()

    # the projects (PIDs) known to the model, needed later for PID calibration of unseen data
    save_known_pids(config)
    # the raw files (RIDs) known to the model, needed later for RID calibration of unseen data
    save_known_rids(config)

    # actual model training & validation
    train_val_pipeline(hyperparameters=config)
