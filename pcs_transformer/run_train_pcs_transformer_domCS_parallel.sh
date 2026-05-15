#!/bin/bash

#SBATCH --job-name=domCS_pred    # 40 combined datasets + PID meta data
#SBATCH -o slurm_output/%x_%j.out     # job name, job id
#SBATCH -e slurm_output/%x_%j.err
#SBATCH --mail-user=ge43mey@mytum.de
#SBATCH --mail-type=ALL

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8     # is enough for the non-GPU things
#SBATCH --mem=50GB              # job using combi of 47 datasets with CSDs agg. on proj. level has Maximum resident set size (kbytes): 4182328 = 4 GB
#SBATCH --partition=shared-gpu   # shared-cpu   # the CPU queue  # shared-gpu
#SBATCH --gres=gpu:2
#SBATCH --nodelist=compms-gpu-2.exbio.wzw.tum.de
#SBATCH --qos=limitgpus
#SBATCH --time=4-0:0            # set time limit


# ================ SETUP ================ #

source $HOME/condaInit.sh
conda activate mt_env

#module load graphviz/12.2.1


# =============== CONFIG ================ #

# get timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")  # year, month, day of month, hour (in 24h schema), minute, second
MODELNAME="domCS_ptm"     # TODO change this if needed!
PROJECTNAME="domCS_whole_data_ptm"   # TODO change this if needed

# create specific identifier for this run
if [ -z "$SLURM_JOB_ID" ]; then
    SPEC_ID="${MODELNAME}_$TIMESTAMP"
    echo "not running under SLURM: $SPEC_ID"
else
    SPEC_ID="${MODELNAME}_${TIMESTAMP}_$SLURM_JOB_ID"
    echo "running under SLURM: $SPEC_ID"
fi

# define specific output dir for this run
OUTPUT_DIR="/cmnfs/proj/CSD_pred/seitz_ptm_integration/${PROJECTNAME}/${SPEC_ID}"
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
    notes: "whole data little augm"
    entity: "pcs_ptm"   # "evaaylaschroeder"
    name: $SPEC_ID
data:
    # these variables are used to feed in separate datasets for train & val & test
    data_source: "/cmnfs/proj/CSD_pred/processed_datasets/train_repo_pt_incl_ptm_incl_nontryptic_little_augm_final.parquet"
    val_data_source: "/cmnfs/proj/CSD_pred/processed_datasets/val_repo_pt_incl_ptm_incl_nontryptic_little_augm_final.parquet"
    # test_data_source: "/cmnfs/proj/CSD_pred/processed_datasets/test_repo_pt_incl_ptm_incl_nontryptic_augm_once_per_seq_final_0.1.parquet"
    # val_ratio: 0.2
    shuffle: True       # new param, before was False (still the default value)
    data_format: "parquet"
    batch_size: 1024      # to be divisible with att. head number  <- there is an interplay between batch size & learning rate, bigger batches require larger learning rates
    encoding_scheme: "unmod"
    dataset_type: "pt"
    dataset_columns_to_keep: ['project', 'raw_file', 'modified_sequence', 'dominant_cs']  # to be able to map tables back to each other
    features_to_extract: ["mod_loss", "mod_gain"]
load_data:
    save: True              # should the processed data be stored for later usage
model:
    embedding_output_dim: 64
    num_heads: 16                 # each attention head tends to a diff. part of the input (thus embedding dimensions & batch size must be divisible by num_heads)
    ff_dim: 32
    transformer_dropout: 0.1
    num_transformer_layers: 6
    num_charges: 6
    model_flavour: "dominant"       # "relative", "dominant", "observed"
    scalar_meta_features_count: 0    # 0 or 4
    # TODO how can we make sure the order fits?
    categorical_meta_feat_nr_cat: [137, 6869]    # [8, 8, 12], [48] or None; the number of entries in the list must fit the number of categorical metadata features (ending w/ "_int_categ") in model_features; per feature, it's number of "real" (the non-absent) categories + 1 is listed, cause nn.Embedding expects values to start from 0 (cause it's an index). For some features the +1 is actually used by the absent token (0), for PID it is unused.
                                                # metadata_features: ["experiment_type_int_categ", "instrument_int_categ", "MQ_version_int_categ"]  # these are the metadata features that are used in the model, they must be contained in model_feature
    metadata_embedding_dim: 6
    meta_integration_way: "pre_transf_concat"    # default is "pre_transf_concat", other options: "pre_transf_mult" or None
    sigmoid_final_activation: False
    sequence_key: "proforma"
    use_ptms_for_prediction: True
shared_of_data_n_model:   # this is passed to methods as is - don't change keys
    max_seq_len: 32
    alphabet: ALPHABET_UNMOD
shared_of_data_n_training:
    sequence_column: "proforma"
    label_column: "dominant_cs_vector"
    model_features: [   # these MUST NOT be contained in dataset_columns_to_keep
        #"flow_rate_scaled", "voltage_scaled", "gradient_length_scaled", "temperature_scaled",
        ##'experiment_type_vector', 'instrument_vector', 'MQ_version_vector',
        #'experiment_type_int_categ', 'instrument_int_categ', 'MQ_version_int_categ',
        ##"PXD_id_vector",
        "project_int_categ", "raw_file_int_categ",
    ]
optimizer:
    lr: 0.000011
    betas: [0.9, 0.98]
    eps: 1.0e-10
loss:
    #loss_method: "cross_entropy_loss"  # this is optional, the 3 model flavours have pre-defined losses
    loss_params:
        reduction: "none"
        # TODO: choose which loss needs which params!
        #scale_factor: 1
        #masking: False
        #kl_alpha: 0.2
    loss_percentile_excl_from_mean: 0.02   # default is None; drop x % of the worst predictions before mean loss calc. per batch during train & val (not test!), to avoid outliers having too much influence on the learning of the model
    return_trimmed: True
    multimodal_weighting: False
training:
    number_gpus: 2
    number_of_epochs: 20          # usually ~ 100, at least 20 for PCS
    metric_list: ["accuracy", "recall", "precision", "specificity", "f1", "mcc"]   # or None
    # early stopper params need to be adjusted based on loss, batch_size & learning_rate job array observations
    early_stopper:
        patience: 5
        min_delta: 0.01   # min_delta: how much bigger validation loss must be than previous validation loss value to enter stopping-phase
    lr_scheduler: "ReduceLROnPlateau"   # options: "ReduceLROnPlateau", "CyclicLR"
    lf_scheduler_params:
        # TODO: choose which scheduler needs which params!
        # ReduceLROnPlateau
        factor: 0.1
        patience: 4
        min_lr: 1.0e-9
        # CyclicLR params:
        #base_lr: 0.00001
        #max_lr: 0.002
        #step_size_up: 400 # this is the default value (spanning several epochs)
EOL

# ============ run training ============= #

echo "start job"

#CUDA_LAUNCH_BLOCKING=1  # for debugging, makes CUDA operations run synchronously and crash exactly where the problem is.

export PYTHONHASHSEED=0

/usr/bin/time -vo "$OUTPUT_DIR/run_stats.txt" python /cmnfs/home/students/a.seitz/pcs_transformer/pcs_transformer/train_pcs_transformer_parallel.py -c "/cmnfs/proj/CSD_pred/seitz_ptm_integration/${PROJECTNAME}/${SPEC_ID}/config.yaml"

echo "job done"
