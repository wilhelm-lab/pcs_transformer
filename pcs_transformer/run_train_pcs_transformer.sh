#!/bin/bash

#SBATCH --job-name=cm-pid40    # combined datasets + PID meta data
#SBATCH -o slurm_output/%x_%j.out     # job name, job id
#SBATCH -e slurm_output/%x_%j.err
#SBATCH --mail-user=ayla.schroeder@tum.de
#SBATCH --mail-type=ALL

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=30GB              # job using combi of top10 (defo 9) datasets has Maximum resident set size (kbytes): 1892104 = 1,8 GB | job using PROSPECT MS2 data has Maximum resident set size (kbytes): 19517300 = 19,6 GB
#SBATCH --partition=shared-gpu   # shared-cpu   # the CPU queue  # shared-gpu
#SBATCH --gpus=1


# ================ SETUP ================ #

source $HOME/condaInit.sh
conda activate pcsTr_dlomix_torch_mini_AyS

module load graphviz/12.2.1


# =============== CONFIG ================ #

# get timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")  # year, month, day of month, hour (in 24h schema), minute, second
MODELNAME="cm-pid40"     # TODO change this if needed!
PROJECTNAME="pid_embedding_combi_many"   # "pid_calibration"  "test_project2"   # TODO change this if needed

# create specific identifier for this run
if [ -z "$SLURM_JOB_ID" ]; then
    SPEC_ID="${MODELNAME}_$TIMESTAMP"
    echo "not running under SLURM: $SPEC_ID"
else
    SPEC_ID="${MODELNAME}_${TIMESTAMP}_$SLURM_JOB_ID"
    echo "running under SLURM: $SPEC_ID"
fi

# define specific output dir for this run
OUTPUT_DIR="/cmnfs/proj/CSD_pred/ayla_transformer/${PROJECTNAME}/$SPEC_ID"
mkdir -p $OUTPUT_DIR

# get absolute path of config file
CONFIG_PATH=$(realpath "$0")


# create config file in specific output_dir, some more parameters are added during runtime & saved in config_updated.yaml
cat > $OUTPUT_DIR/config.yaml << EOL
general:
    verbose: 1
    output_dir: $OUTPUT_DIR
    config_path: $CONFIG_PATH
    model_name: $MODELNAME
wandb:
    project: $PROJECTNAME # set the wandb project name where this run will be logged
    notes: "changed from simple metadata integration to usage of nn.Embedding() - relevant for categorical metadata features. scalar ones still linear"
    #entity: "evaaylaschroeder"
    entity: "csd_pred"
    name: $SPEC_ID
data:
    # these 2 variables are used to create train & val split from 1 dataset
    #data_source: "/cmnfs/proj/CSD_pred/seitz_datasets/project_wise_agg/repo_csd_per_proj_nonPTM_inclMeta.parquet"
    #val_ratio: 0.2   # dataset class splits data randomly into train & val (no test!)

    # these variables are used to feed in separate datasets for train & val & test
    data_source: "/cmnfs/proj/CSD_pred/seitz_datasets/project_wise_agg/all/repo_csd_combi40_train.parquet"
    val_data_source: "/cmnfs/proj/CSD_pred/seitz_datasets/project_wise_agg/all/repo_csd_combi40_val.parquet"
    test_data_source: "/cmnfs/proj/CSD_pred/seitz_datasets/project_wise_agg/all/repo_csd_combi40_test.parquet"
    shuffle: True       # new param, before was False (still the default value)

    data_format: "parquet"
    sequence_column: "proforma"
    label_column: "dominant_cs_vector"
    batch_size: 512      # to be divisible with att. head number  <- there is an interplay between batch size & learning rate, bigger batches require larger learning rates
    encoding_scheme: 'naive-mods'   # otherwise all modifications are removed, but we want to keep stuff like ox or cam
    dataset_type: "pt"
    dataset_columns_to_keep: ['PXD_id', 'modified_sequence', 'dominant_cs']  # to be able to map tables back to each other
    model_features: [   # these MUST NOT be contained in dataset_columns_to_keep
        #"flow_rate_scaled", "voltage_scaled", "gradient_length_scaled", "temperature_scaled",
        ##'experiment_type_vector', 'instrument_vector', 'MQ_version_vector',
        #'experiment_type_int_categ', 'instrument_int_categ', 'MQ_version_int_categ',
        ##"PXD_id_vector",
        "PXD_id_int_categ",
    ]
model:
    embedding_output_dim: 64
    num_heads: 16                   # each attention head tends to a diff. part of the input (thus embedding dimensions & batch size must be divisible by num_heads)
    ff_dim: 32
    transformer_dropout: 0.1
    num_transformer_layers: 6
    num_charges: 6
    model_flavour: "dominant"       # "relative", "dominant", "observed"
    scalar_meta_features_count: 0    # 0 or 4
    # TODO how can we make sure the order fits?
    categorical_meta_feat_nr_cat: [48]    # [8, 8, 12], [48] or None; the number of entries in the list must fit the number of categorical metadata features (ending w/ "_int_categ") in model_features; per feature, it's number of "real" (the non-absent) categories + 1 is listed, cause nn.Embedding expects values to start from 0 (cause it's an index). For some features the +1 is actually used by the absent token (0), for PID it is unused.
                                                # metadata_features: ["experiment_type_int_categ", "instrument_int_categ", "MQ_version_int_categ"]  # these are the metadata features that are used in the model, they must be contained in model_feature
    metadata_embedding_dim: 4
    meta_integration_way: "pre_transf_concat"    # default is "pre_transf_concat", other options: "pre_transf_mult" or None
shared_of_data_n_model:   # this is passed to methods as is - don't change keys
    max_seq_len: 30
    alphabet: PTMS_ALPHABET
optimizer:
    lr: 0.001
    betas: [0.9, 0.98]
    eps: 1.0e-09
training:
    #loss_method: "mean_squared_error_loss"  # this is optional, the 3 model flavours have pre-defined losses

    number_of_epochs: 100          # usually ~ 100, at least 20 for PCS

    metric_list: ["euclid_dist", "euclid_sim", "cosine_sim", "cross_entropy", "mae", "mse", "masked_mse", "masked_mae", "pcc", "kl_div"]   # None or list with: ["euclid_dist", "euclid_sim", "cosine_sim", "cross_entropy", "mae", "mse", "masked_mse", "masked_mae", "pcc", "kl_div"] # , "js_div" still needs some fixing
    loss_percentile_excl_from_mean: 0.03   # default is None; drop x % of the worst predictions before mean loss calc. per batch during train & val (not test!), to avoid outliers having too much influence on the learning of the model

    # early stopper params need to be adjusted based on loss, batch_size & learning_rate job array observations
    early_stopper_patience: 20
    early_stopper_min_delta: 0.0001   # min_delta: how much bigger validation loss must be than previous validation loss value to enter stopping-phase

    lr_scheduler: "ReduceLROnPlateau"   # options: "ReduceLROnPlateau", "CyclicLR"
    # ReduceLROnPlateau params:
    lr_scheduler_factor: 0.1
    lr_scheduler_patience: 5
    lr_scheduler_min_lr: 1.0e-05
    # CyclicLR params:
    lr_scheduler_base_lr: 0.00001
    lr_scheduler_max_lr: 0.002
    lr_scheduler_step_size_up: 400 # this is the default value (spanning several epochs)
EOL

# ============ run training ============= #

echo "start job"

#CUDA_LAUNCH_BLOCKING=1  # for debugging, makes CUDA operations run synchronously and crash exactly where the problem is.

/usr/bin/time -vo "$OUTPUT_DIR/run_stats.txt" python /cmnfs/home/a.schroeder/dev/wilhelm-lab/pcs_transformer/pcs_transformer/train_pcs_transformer.py -c $OUTPUT_DIR/config.yaml

echo "job done"
