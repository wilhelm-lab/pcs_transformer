"""train & validate PyTorch Transformer-Encoder Precursor Charge State Predictor

uses dataset class of dlomix

Author: Ayla Schröder
"""

import os
import argparse
import pickle
import re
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
from tqdm.auto import tqdm

# Set DLOMIX backend
os.environ["DLOMIX_BACKEND"] = "pytorch"

from dlomix.constants import PTMS_ALPHABET
from dlomix.data import ChargeStateDataset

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
)

# --- ALPHABET SETUP ---
def additional_modifications_to_alphabet(PTMS_ALPHABET):
    PTMS_ALPHABET["C[UNIMOD:6]"] = 57
    PTMS_ALPHABET["[UNIMOD:27]-"] = 58
    PTMS_ALPHABET["[UNIMOD:28]-"] = 59
    PTMS_ALPHABET["[UNIMOD:36]-"] = 60
    with open('/cmnfs/home/students/a.seitz/data/saved_gained_atoms.pkl', 'rb') as file:
        gained_atoms = pickle.load(file)
    subs = pd.read_csv('/cmnfs/home/students/a.seitz/data/aa_substitutions_list.csv')
    for unimod in gained_atoms.keys():
        if unimod in PTMS_ALPHABET.keys(): continue
        if len(re.findall('UNIMOD:', unimod)) == 1:
            unimod_id = int(re.sub(r'\w?\[UNIMOD:', '', unimod)[:-1])
            if unimod_id not in list(subs['record_id']): continue
            orig_aa = subs.loc[subs['record_id'] == unimod_id, 'to_aa'].item()
            encoded_number = PTMS_ALPHABET[orig_aa]
        else:
            wo_mod = re.sub(r'\[UNIMOD:\d{1,4}\]$', '', unimod)
            unimod_id = int(re.sub(r'\w?\[UNIMOD:', '', wo_mod)[:-1])
            if unimod_id not in list(subs['record_id']): continue
            orig_aa = subs.loc[subs['record_id'] == unimod_id, 'to_aa'].item()
            mod = re.findall(r'\[UNIMOD:\d{1,4}\]$', unimod)[0]
            encoded_number = PTMS_ALPHABET[f'{orig_aa}{mod}']
        PTMS_ALPHABET[unimod] = encoded_number
    return PTMS_ALPHABET

PTMS_ALPHABET = additional_modifications_to_alphabet(PTMS_ALPHABET)

# --- PADDING COLLATOR ---
def pad_collate(batch):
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

# --- DDP SETUP ---
def setup(rank, world_size):
    torch.cuda.set_device(rank)
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    # High timeout to prevent disconnects during long validation/logging
    dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=timedelta(minutes=150))

def cleanup():
    dist.destroy_process_group()

# --- TRAINING PIPELINE ---
def train_val_pipeline(rank, world_size, config, train_cache_path, val_cache_path):
    try:
        setup(rank, world_size)
        device = torch.device(f"cuda:{rank}")
        
        if rank == 0:
            wandb.init(**config["wandb"], config=config)
        
        active_config = config
        output_dir = Path(config['general']['output_dir'])
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)

        # Sync after directory creation
        dist.barrier()

        train_ds = load_from_disk(train_cache_path)
        val_ds = load_from_disk(val_cache_path)
        train_ds.set_format(type='torch')
        val_ds.set_format(type='torch')

        train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
        train_loader = DataLoader(
            train_ds, batch_size=active_config["data"]["batch_size"], 
            sampler=train_sampler, num_workers=0, pin_memory=True, collate_fn=pad_collate
        )
        
        # All ranks need a val_loader if validate_one_epoch is called, 
        # but here we follow your pattern of Rank 0 validating.
        val_loader = DataLoader(val_ds, batch_size=active_config["data"]["batch_size"], shuffle=False, collate_fn=pad_collate)

        model = PrecursorChargeStateTransformerEncoder(
            **active_config["model"], max_seq_len=active_config["shared_of_data_n_model"]["max_seq_len"], alphabet=PTMS_ALPHABET
        ).to(device)
        model = DDP(model, device_ids=[rank], output_device=rank)

        criterion = initialize_loss_criterion(
            loss_name=active_config["loss"].get("loss_method"),
            loss_params=active_config["loss"]["loss_params"],
            model_flavour=active_config["model"]["model_flavour"],
        )
        optimizer = optim.Adam(model.parameters(), **active_config["optimizer"])
        scheduler = initialize_lr_scheduler(optimizer, active_config["training"])
        early_stopper = EarlyStopper(**active_config["training"]["early_stopper"])

        #print(time.time())
        for epoch in range(active_config["training"]["number_of_epochs"]):
            print(epoch)
            train_sampler.set_epoch(epoch)
            model.train()
            train_loss_sum = torch.tensor(0.0).to(device)
            
            for batch in tqdm(train_loader, disable=(rank != 0), desc=f"Epoch {epoch}"):
                train_seq = batch[active_config["shared_of_data_n_training"]["sequence_column"]].to(device, dtype=torch.long)
                train_label = batch[active_config["shared_of_data_n_training"]["label_column"]].to(device, dtype=torch.float32)
                scalar_meta, cat_meta = metadata_tensor_collector(batch, active_config["shared_of_data_n_training"]["model_features"], device)

                optimizer.zero_grad()
                prediction = model(
                    inputs={
                        active_config["shared_of_data_n_training"]["sequence_column"]: train_seq, 
                        'mod_loss': batch["mod_loss"].to(device, dtype=torch.float32), 
                        'mod_gain': batch["mod_gain"].to(device, dtype=torch.float32)
                    },
                    list_of_scalar_meta_tensors=scalar_meta,
                    list_of_categorical_meta_tensors=cat_meta
                )
                loss = calc_loss(prediction, train_label, criterion, active_config["loss"]["loss_percentile_excl_from_mean"])
                loss.backward()
                optimizer.step()
                train_loss_sum += loss.item()

            # Average training loss across all ranks
            dist.all_reduce(train_loss_sum, op=dist.ReduceOp.SUM)
            avg_train_loss = train_loss_sum / (world_size * len(train_loader))

            # --- SYNCHRONIZATION POINT BEFORE VALIDATION ---
            dist.barrier()
            #print(time.time())

            stop_signal = torch.tensor(0.0).to(device)
            val_loss = torch.tensor(0.0).to(device)

            if rank == 0:
                val_loss_sum, eval_metrics_per_batch = validate_one_epoch(
                    model=model.module,
                    val_loader=val_loader, 
                    data_column_kwargs=active_config["shared_of_data_n_training"],
                    criterion=criterion,
                    loss_percentile_excl_from_mean=active_config["loss"]["loss_percentile_excl_from_mean"],
                    training_kwargs=active_config["training"], device=device
                )
                eval_metrics_per_epoch = compute_epoch_metrics(
                    train_loss_sum,
                    val_loss_sum,
                    len(train_loader),
                    len(val_loader),
                    eval_metrics_per_batch
                )

                eval_metrics_per_epoch.update({
                    'train_loss': avg_train_loss.item(),
                    'val_loss': val_loss_sum / len(val_loader),
                    'epoch': epoch, 
                    'current_lr': optimizer.param_groups[0]["lr"]
                })
                val_loss.fill_(eval_metrics_per_epoch["val_loss"])
                
                wandb.log(eval_metrics_per_epoch)
                save_checkpoint(output_dir / "checkpoint.pt", 
                                model.module, 
                                optimizer, 
                                scheduler, 
                                epoch)

                if early_stopper.early_stop(eval_metrics_per_epoch["val_loss"], 
                                            model, 
                                            optimizer, 
                                            scheduler, 
                                            epoch, 
                                            output_dir
                ):
                    stop_signal += 1.0
                
                print(f"Epoch {epoch} finished. Val Loss: {eval_metrics_per_epoch['val_loss']:.4f}")

            # --- SYNCHRONIZATION POINT AFTER VALIDATION ---
            # Rank 0 broadcasts the stop signal to Ranks 1 and 2
            dist.barrier()
            dist.broadcast(val_loss, src=0)

            scheduler.step(val_loss.item())

            dist.broadcast(stop_signal, src=0)

            # Final barrier to ensure all processes move to the next epoch together
            dist.barrier()
            #print(time.time())

            if stop_signal.item() > 0:
                break

        if rank == 0:
            wandb.finish()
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
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config_path", required=True)
    args = parser.parse_args()

    with open(args.config_path, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    config["optimizer"]["betas"] = tuple(config["optimizer"]["betas"])
    config["shared_of_data_n_model"]["alphabet"] = 'extended PTMS_ALPHABET'

    #print(time.time())
    # Step 1: Process and Cache once in main process
    print("Main Process: Preparing HuggingFace cache...")
    full_data = ChargeStateDataset(
        **config["data"], **config["shared_of_data_n_training"],
        max_seq_len=config["shared_of_data_n_model"]["max_seq_len"],
        alphabet=PTMS_ALPHABET
    )

    train_cache_path = os.path.abspath("./tmp_train_dataset")
    val_cache_path = os.path.abspath("./tmp_val_dataset")
    
    full_data.tensor_train_data.dataset.save_to_disk(train_cache_path)
    full_data.tensor_val_data.dataset.save_to_disk(val_cache_path)
    #print(time.time())

    # Step 2: Spawn
    world_size = 3
    mp.spawn(train_val_pipeline, args=(world_size, config, train_cache_path, val_cache_path), nprocs=world_size, join=True)

    shutil.rmtree(train_cache_path)
    shutil.rmtree(val_cache_path)