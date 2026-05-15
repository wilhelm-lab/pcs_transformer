"""train & validate PyTorch Transformer-Encoder Precursor Charge State Predictor

uses dataset class of dlomix and multiprocessing to compute training (not validation) on multiple GPUs in parallel

Base script by Ayla Schröder, but extended to multi-GPU setup by Gemini and extended to newer version of training
and validation including relative charge state by Annette Seitz

        Google Gemini (Large Language Model), 2025. Prompts and answers deleted due to Privacy Settings.
"""

import os
import argparse
import random
import shutil
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.utils.rnn import pad_sequence
import torch.multiprocessing as mp
import wandb
import yaml
from datasets import load_from_disk

os.environ["DLOMIX_BACKEND"] = "pytorch"

from dlomix.constants import ALPHABET_UNMOD

from model import PrecursorChargeStateTransformerEncoder
from utils import (
    EarlyStopper,
    calc_loss,
    compute_epoch_metrics,
    initialize_loss_criterion,
    initialize_lr_scheduler,
    metadata_tensor_collector,
    save_checkpoint,
    validate_one_epoch,
    load_data,
    load_n_parse_config,
)

def pad_collate(batch):
    """
    Is probably redundant, as the sequences are padded to same length, but
    this should have already been done by the ChargeStateDataset class.
    
    :param batch: The sequences that are padded.
    """
    keys = batch[0].keys()
    collated_batch = {}
    for key in keys:
        elems = [item[key] for item in batch]
        if isinstance(elems[0], str):
            collated_batch[key] = elems
        elif isinstance(elems[0], torch.Tensor):
            if elems[0].dim() == 1 and any(len(e) != len(elems[0]) for e in elems):
                collated_batch[key] = pad_sequence(elems, batch_first=True, padding_value=0)
            else:
                collated_batch[key] = torch.stack(elems)
        else:
            try:
                collated_batch[key] = torch.tensor(elems)
            except ValueError:
                collated_batch[key] = elems
    return collated_batch

def setup(rank: int, world_size: int):
    # set device, address, and port for the current GPU
    torch.cuda.set_device(rank)
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    # initialization of distributed process group -> GPUs can talk to each other
    # high timeout to prevent disconnects during long data loading
    dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=timedelta(minutes=150))

def seed_worker():
    # set a specific seed for data loading
    worker_seed = torch.initial_seed() % 2**1024
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def cleanup():
    # clean the remaining processes
    dist.destroy_process_group()

def train_val_pipeline(rank, world_size, config, train_cache_path, val_cache_path):
    try:
        # setup each GPU and wandb for each GPU and store config
        setup(rank, world_size)
        device = torch.device(f"cuda:{rank}")
        
        if rank == 0:
            wandb.init(**config["wandb"], config=config)
        
        active_config = config
        output_dir = Path(config["general"]["output_dir"])
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)

        # synchronization after directory creation
        dist.barrier()

        # load data from temporary path
        train_ds = load_from_disk(train_cache_path)
        val_ds = load_from_disk(val_cache_path)
        train_ds.set_format(type="torch")
        val_ds.set_format(type="torch")

        # ensures that all GPUs get different, non-overlapping parts of each batch
        # distributes indices to GPUs
        train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
        # distributes data to GPUs using the indices from Distributed Sampler
        train_loader = DataLoader(
            train_ds, batch_size=active_config["data"]["batch_size"], 
            sampler=train_sampler, num_workers=0, pin_memory=True, collate_fn=pad_collate, worker_init_fn=seed_worker
        )
        
        # validation only on GPU0 -> no distributed val_loader
        val_loader = DataLoader(val_ds, batch_size=active_config["data"]["batch_size"], shuffle=False, collate_fn=pad_collate)

        # load model
        model = PrecursorChargeStateTransformerEncoder(
            **active_config["model"], max_seq_len=active_config["shared_of_data_n_model"]["max_seq_len"], alphabet=ALPHABET_UNMOD
        ).to(device)
        # uncomment if want to continue training on previously saved model (e.g. to have identical starting point for
        # comparison between 1-GPU and 3-GPU model)
        #sd = torch.load('/cmnfs/proj/CSD_pred/seitz_ptm_integration/base_model_state_dict.pt', weights_only=False)
        #model.load_state_dict(sd)
        # normalize data using statistics from all GPUs
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[rank], output_device=rank)

        criterion = initialize_loss_criterion(
            loss_name=active_config["loss"]["loss_method"]
            if "loss_method" in active_config["loss"]
            else None,
            loss_params=active_config["loss"]["loss_params"],
            model_flavour=active_config["model"]["model_flavour"],
        )
        # initialize optimizer
        optimizer = optim.Adam(model.parameters(), **active_config["optimizer"])
        scheduler = initialize_lr_scheduler(optimizer, active_config["training"])
        early_stopper = EarlyStopper(**active_config["training"]["early_stopper"])

        eval_metrics_across_epochs = []
        trimmed_rows = []
        
        for epoch in range(active_config["training"]["number_of_epochs"]):
            # coordination between GPUs
            train_sampler.set_epoch(epoch)
            model.train()
            train_loss_sum = torch.tensor([0.0]).to(device)
            train_step_count = 0
            
            # TODO can try to make a separate method but did not work when I started with multi-GPU
            for b_nr, batch in enumerate(train_loader, start=1):
                # training
                train_seq = batch[active_config["shared_of_data_n_training"]["sequence_column"]].to(
                    device, dtype=torch.long
                )
                train_label = batch[active_config["shared_of_data_n_training"]["label_column"]].to(
                    device, dtype=torch.float32
                )
                scalar_meta, cat_meta = metadata_tensor_collector(
                    batch, active_config["shared_of_data_n_training"]["model_features"], device
                )

                if "mod_loss" in batch and "mod_gain" in batch:
                    inputs = {
                        active_config["shared_of_data_n_training"]["sequence_column"]: train_seq, 
                        "mod_loss": batch["mod_loss"].to(device, dtype=torch.float32), 
                        "mod_gain": batch["mod_gain"].to(device, dtype=torch.float32)
                    }
                else:
                    inputs = {active_config["shared_of_data_n_training"]["sequence_column"]: train_seq}

                optimizer.zero_grad()

                prediction = model(
                    inputs=inputs,
                    list_of_scalar_meta_tensors=scalar_meta,
                    list_of_categorical_meta_tensors=cat_meta
                )
                train_loss, trimmed_train = calc_loss(
                    prediction=prediction,
                    label=train_label,
                    criterion=criterion,
                    loss_percentile_excl_from_mean=active_config["loss"]["loss_percentile_excl_from_mean"],
                    multimodal_weighting=active_config["loss"]["multimodal_weighting"],
                    return_trimmed=active_config["loss"]["return_trimmed"],
                    sample_sequences=train_seq,
                )

                if trimmed_train is not None:
                    # add batch nr
                    trimmed_train["batch_nr"] = b_nr

                train_loss.backward()  # torch.ones_like(train_loss) # not needed for scalar loss
                optimizer.step()

                train_step_count += len(train_seq)
                train_loss_sum += train_loss.item()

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
                            "rank": rank,
                        }
                    )
            
            # synchronize before exchange of values across GPUs
            dist.barrier()
            # average training loss across GPUs
            dist.all_reduce(train_loss_sum, op=dist.ReduceOp.SUM)
            avg_train_loss = train_loss_sum / (world_size * len(train_loader))

            # synchronization before validation
            dist.barrier()

            stop_signal = torch.tensor(0.0).to(device)
            val_loss = torch.tensor(0.0).to(device)

            if rank == 0:
                # no training_kwargs if dominant charge to make correct evaluation
                if active_config["model"]["model_flavour"] == 'dominant':
                    training_kwargs = None
                else:
                    training_kwargs=active_config["training"]
                
                val_loss_sum, eval_metrics_per_batch, trimmed_val = validate_one_epoch(
                    model=model.module,
                    val_loader=val_loader, 
                    data_column_kwargs=active_config["shared_of_data_n_training"],
                    criterion=criterion,
                    loss_percentile_excl_from_mean=active_config["loss"]["loss_percentile_excl_from_mean"],
                    multimodal_weighting=active_config["loss"]["multimodal_weighting"],
                    training_kwargs=training_kwargs, 
                    device=device,
                    return_trimmed=active_config["loss"]["return_trimmed"],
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
                                "rank": 0, # add 
                            }
                        )

                # aggregate metrics
                eval_metrics_per_epoch = compute_epoch_metrics(
                    train_loss_sum,
                    val_loss_sum,
                    train_loader_len=len(train_loader),
                    val_loader_len=len(val_loader),
                    eval_metrics_per_batch=eval_metrics_per_batch
                )

                # add epoch and update train_loss with regard to world size
                eval_metrics_per_epoch.update({
                    "train_loss": avg_train_loss.item(),
                    "epoch": epoch, 
                    "current_lr": optimizer.param_groups[0]["lr"]
                })
                val_loss = eval_metrics_per_epoch["val_loss"]
                
                # scheduler step for ReduceLROnPlateau
                if active_config["training"]["lr_scheduler"] == "ReduceLROnPlateau":
                    scheduler.step(eval_metrics_per_epoch["val_loss"])
                    eval_metrics_per_epoch["current_lr"] = scheduler.optimizer.param_groups[
                        0
                    ]["lr"]

                wandb.log(eval_metrics_per_epoch)
                eval_metrics_across_epochs.append(eval_metrics_per_epoch)

                save_checkpoint(path=output_dir / "checkpoint.pt", 
                                model=model,
                                optimizer=optimizer, 
                                scheduler=scheduler, 
                                epoch=epoch)

                if early_stopper.early_stop(eval_metrics_per_epoch["val_loss"], 
                                            model=model, 
                                            optimizer=optimizer, 
                                            scheduler=scheduler, 
                                            epoch=epoch, 
                                            path=output_dir
                ):
                    stop_signal += 1.0
                
            # synchronization after validation
            # rank 0 broadcasts the stop signal to Ranks 1 and 2
            dist.barrier()
            dist.broadcast(val_loss, src=0)

            scheduler.step(val_loss.item())

            dist.broadcast(stop_signal, src=0)

            # final barrier to ensure all processes move to the next epoch together
            dist.barrier()

            if stop_signal.item() > 0:
                break
        
        # wait before synchronization of trimmed_rows
        dist.barrier()
        # synchronize list with all trimmed rows across GPUs
        combined_list_of_lists = [None for _ in range(world_size)]
        dist.all_gather_object(combined_list_of_lists, trimmed_rows)

        if rank == 0:
            # make one list from the lists from all GPUs
            trimmed_rows = [row for gpu_list in combined_list_of_lists for row in gpu_list]

            # restore best model if available
            best_model_state = early_stopper.best_model_state
            if best_model_state is not None:
                model.load_state_dict(best_model_state)

            # save the eval metrics (csv cause 1 row per epoch)
            eval_metrics_df = pd.DataFrame(eval_metrics_across_epochs)
            eval_metrics_df.to_csv(output_dir / "eval_metrics.csv")
            # plot_eval_metrics(
            #     eval_metrics_df=eval_metrics_df, outdir=output_dir
            # )

            # save trimmed samples info if any
            if len(trimmed_rows) > 0:
                trimmed_df = pd.DataFrame(trimmed_rows)
                trimmed_df.to_parquet(
                    output_dir / "trimmed_cases.parquet",
                    index=False,
                )

            # save the models state_dict (contains all the weights and biases of the model) - recommended approach:
            torch.save(
                model.state_dict(),
                output_dir / "trained_pcs_model_state_dict.pt",
            )

            wandb.finish()
            if wandb.run is not None:
                shutil.rmtree(wandb.run.dir)  # Delete the local W&B run directory

    finally:
        cleanup()

if __name__ == "__main__":
    # Ensure deterministic behavior of all components, that use random number generators
    # (partially under the hood, e.g., weight initialization, random shuffling of data, stochastic optimizers)
    torch.backends.cudnn.deterministic = True
    random.seed(hash("setting random seeds") % 2**32 - 1)
    np.random.seed(hash("improves reproducibility") % 2**32 - 1)
    torch.manual_seed(hash("by removing stochasticity") % 2**32 - 1)
    torch.cuda.manual_seed_all(hash("so runs are repeatable") % 2**32 - 1)
        
    print(torch.cuda.device_count())
    print(
        "GPU available:", torch.cuda.is_available()
    )  # should return True if CUDA is available
    if torch.cuda.is_available():
        print(
            "available GPU name", torch.cuda.get_device_name(0)
        )  # should return the name of the GPU
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device used for this run: {device}")

    # parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config_path", required=True)
    args = parser.parse_args()

    # load config
    config = load_n_parse_config(args.config_path)

    # preprocess data and store at temporary path so that GPUs can later all read processed data from there
    # instead of all GPUs processing data in parallel 
    full_data = load_data(config)
    train_cache_path = os.path.abspath(f"./tmp_train_dataset")
    val_cache_path = os.path.abspath(f"./tmp_val_dataset")
    full_data.tensor_train_data.dataset.save_to_disk(train_cache_path)
    full_data.tensor_val_data.dataset.save_to_disk(val_cache_path)
    
    # spawn subprocesses for each GPU and train model
    world_size = config["training"]["number_gpus"]
    mp.spawn(train_val_pipeline, args=(world_size, config, train_cache_path, val_cache_path), nprocs=world_size, join=True)

    # remove temporary data
    shutil.rmtree(train_cache_path)
    shutil.rmtree(val_cache_path)