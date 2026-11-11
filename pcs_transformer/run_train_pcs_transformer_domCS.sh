#!/bin/bash

#SBATCH --job-name=cm-domCS    # 40 combined datasets + PID meta data
#SBATCH -o slurm_output/%x_%j.out     # job name, job id
#SBATCH -e slurm_output/%x_%j.err
#SBATCH --mail-user=ayla.schroeder@tum.de
#SBATCH --mail-type=ALL

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2     # is enough for the non-GPU things
#SBATCH --mem=30GB              # job using combi of 47 datasets with CSDs agg. on proj. level has Maximum resident set size (kbytes): 4182328 = 4 GB
#SBATCH --partition=shared-gpu   # shared-cpu   # the CPU queue  # shared-gpu
#SBATCH --gres=gpu:1
#SBATCH --qos=limitgpus

# ================ SETUP ================ #

source $HOME/condaInit.sh
conda activate pcsTr_dlomix_torch_Nov26_mini_AyS

module load graphviz/12.2.1


# =============== CONFIG ================ #

# get timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")  # year, month, day of month, hour (in 24h schema), minute, second
MODELNAME="cm-domCS"     # TODO change this if needed!
PROJECTNAME="rerun_models_for_publ"   # TODO change this if needed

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
    # optional: processed (encoded) dataset is saved here & reused by later runs with identical data settings
    processed_dataset_dir: /cmnfs/proj/CSD_pred/seitz_datasets/groundtruth_data_choices_Nov26/one_seq_per_raw/processed_datasets/domCS_combi40_PIDRID_len40
wandb:
    project: $PROJECTNAME # set the wandb project name where this run will be logged
    notes: "new data based on Aylas Biosaur pipeline, no deduplication of peptides across raw files or projects; data split in venn-field manner across projects. PID & RID as metadata. Combi of 40 biggest projects (of 46). Architecture B: d_model 64, 4 heads (16 dims each), ff_dim 256 (vs. 16 heads, ff_dim 32)."
    entity: "csd_pred"   # "evaaylaschroeder"
    name: $SPEC_ID
data:
    # these variables are used to feed in separate datasets for train & val & test
    data_source: "/cmnfs/proj/CSD_pred/seitz_datasets/groundtruth_data_choices_Nov26/one_seq_per_raw/repo_csd_combi40_train.parquet"
    val_data_source: "/cmnfs/proj/CSD_pred/seitz_datasets/groundtruth_data_choices_Nov26/one_seq_per_raw/repo_csd_combi40_val.parquet"
    test_data_source: "/cmnfs/proj/CSD_pred/seitz_datasets/groundtruth_data_choices_Nov26/one_seq_per_raw/repo_csd_combi40_test.parquet"
    shuffle: True       # new param, before was False (still the default value); dlomix only shuffles the training data (new order every epoch), never the validation data
    data_format: "parquet"
    batch_size: 2048      # there is an interplay between batch size & learning rate, bigger batches require larger learning rates
    encoding_scheme: 'naive-mods'   # otherwise all modifications are removed, but we want to keep stuff like ox or cam
    dataset_type: "pt"
    dataset_columns_to_keep: ['PXD_id', 'raw_file', 'modified_sequence', 'dominant_cs']  # to be able to map tables back to each other
model:
    embedding_output_dim: 64
    num_heads: 4                    # each attention head tends to a diff. part of the input; embedding_output_dim must be divisible by num_heads (16 dims per head)
    ff_dim: 256                    # 4 x embedding_output_dim
    transformer_dropout: 0.1
    num_transformer_layers: 6
    num_charges: 6
    model_flavour: "dominant"       # "relative", "dominant", "observed"
    scalar_meta_features_count: 0    # 0 or 4
    # TODO how can we make sure the order fits?
    categorical_meta_feat_nr_cat: [41, 1309]    # [8, 8, 12], [48] or None; the number of entries in the list must fit the number of categorical metadata features (ending w/ "_int_categ") in model_features; per feature, it's number of "real" (the non-absent) categories + 1 is listed, cause nn.Embedding expects values to start from 0 (cause it's an index). For some features the +1 is actually used by the absent token (0), for PID it is unused.
                                                # metadata_features: ["experiment_type_int_categ", "instrument_int_categ", "MQ_version_int_categ"]  # these are the metadata features that are used in the model, they must be contained in model_feature
    metadata_embedding_dim: 6
    meta_integration_way: "pre_transf_concat"    # default is "pre_transf_concat", other options: "pre_transf_mult" or None
shared_of_data_n_model:   # this is passed to methods as is - don't change keys
    max_seq_len: 40     # max. peptide length in residues; dlomix adds the 2 terminus tokens on top (encoded width: 42). Longer peptides are dropped from train & val.
    alphabet: null      # learned by dlomix from train & val; the learned one is written to config_updated.yaml
shared_of_data_n_training:
    sequence_column: "proforma"
    label_column: "dominant_cs_vector"
    model_features: [   # these MUST NOT be contained in dataset_columns_to_keep
        #"flow_rate_scaled", "voltage_scaled", "gradient_length_scaled", "temperature_scaled",
        ##'experiment_type_vector', 'instrument_vector', 'MQ_version_vector',
        #'experiment_type_int_categ', 'instrument_int_categ', 'MQ_version_int_categ',
        ##"PXD_id_vector",
        "PXD_id_int_categ", "raw_file_int_categ",
    ]
optimizer:
    lr: 0.001
    betas: [0.9, 0.98]
    eps: 1.0e-09
loss:
    #loss_method: "cross_entropy_loss"  # this is optional, the 3 model flavours have pre-defined losses
    loss_params:
        reduction: "none"
        # TODO: choose which loss needs which params!
        #normalization: "entmax"   #"softmax", "entmax", None
        #scale_factor: 100
        #masking: False
        #combi_factor: 0.5
    loss_percentile_excl_from_mean: 0.03   # default is None; drop x % of the worst predictions before mean loss calc. per batch during train & val (not test!), to avoid outliers having too much influence on the learning of the model
    return_trimmed: True   # saves the trimmed training samples per epoch
    multimodal_weighting: False   # only relevant & applicable for CSD case
training:
    seed: 42    # used for all random number generators
    number_of_epochs: 100          # usually ~ 100, at least 20 for PCS
    metric_list: None  #[
        #"euclid_dist", "mae", "mse", "root_cosine_dist", "js_div", "wasserstein",
        #"pcc",
        #]   # or None
    # dominant CS: the early stopper & ReduceLROnPlateau monitor the MCC across the whole (untrimmed) validation set
    early_stopper:
        patience: 12   #(2 × (scheduler patience + 1))
        min_delta: 0.001   # relative: the validation MCC must rise by >= 0.1 % (~0.0009 at MCC 0.89) to reset the patience; the best model state is kept regardless
    warmup:   # linear LR increase per batch before the lr_scheduler takes over; remove to disable
        epochs: 3
        start_factor: 0.01
    lr_scheduler: "ReduceLROnPlateau"   # options: "ReduceLROnPlateau", "CyclicLR"
    lf_scheduler_params:
        # TODO: choose which scheduler needs which params!
        # ReduceLROnPlateau (mode is set by the training script: "max" for the MCC of the dominant CS)
        factor: 0.1
        patience: 5
        min_lr: 1.0e-05
        # CyclicLR params:
        #base_lr: 0.00001
        #max_lr: 0.002
        #step_size_up: 400 # this is the default value (spanning several epochs)
EOL

# ============ run training ============= #

echo "start job"

#CUDA_LAUNCH_BLOCKING=1  # for debugging, makes CUDA operations run synchronously and crash exactly where the problem is.

/usr/bin/time -vo "$OUTPUT_DIR/run_stats.txt" python /cmnfs/home/a.schroeder/dev/wilhelm-lab/pcs_transformer/pcs_transformer/train_pcs_transformer.py -c $OUTPUT_DIR/config.yaml

echo "job done"
