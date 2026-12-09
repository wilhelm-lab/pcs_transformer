#!/bin/bash

#SBATCH --job-name=cm-Went15RPS
#SBATCH -o slurm_output/%x_%j.out     # job name, job id
#SBATCH -e slurm_output/%x_%j.err
#SBATCH --mail-user=ayla.schroeder@tum.de
#SBATCH --mail-type=ALL

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=30GB
#SBATCH --partition=shared-gpu
#SBATCH --exclude=compms-gpu-1.exbio.wzw.tum.de  # has 1/3 broken GPU card, but can't exclude just that card...
#SBATCH --gres=gpu:1
#SBATCH --qos=limitgpus


# ================ SETUP ================ #

source $HOME/condaInit.sh
conda activate pcsTr_dlomix_torch_Nov26_mini_AyS

module load graphviz/12.2.1


# =============== CONFIG ================ #

# get timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")  # year, month, day of month, hour (in 24h schema), minute, second
MODELNAME="cm-Went15RPS"
PROJECTNAME="rerun_models_for_publ"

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
    processed_dataset_dir: /cmnfs/proj/CSD_pred/seitz_datasets/groundtruth_data_choices_Nov26/one_seq_per_raw/processed_datasets/CSD_combi40_PID_len40
    #processed_dataset_dir: /cmnfs/proj/CSD_pred/seitz_datasets/groundtruth_data_choices_Nov26/one_seq_per_raw/processed_datasets/CSD_combi40_PIDRID_len40   # PID & RID
wandb:
    project: $PROJECTNAME # set the wandb project name where this run will be logged
    notes: "data based on Aylas Biosaur pipeline, no deduplication of peptides across raw files or projects; data split in venn-field manner across projects. PID as metadata (RID adds little; PID & RID: see the commented settings). Combi of 40 biggest projects (of 46). Try out different loss functions."
    entity: "csd_pred"
    name: $SPEC_ID
data:
    data_source: "/cmnfs/proj/CSD_pred/seitz_datasets/groundtruth_data_choices_Nov26/one_seq_per_raw/repo_csd_combi40_train.parquet"
    val_data_source: "/cmnfs/proj/CSD_pred/seitz_datasets/groundtruth_data_choices_Nov26/one_seq_per_raw/repo_csd_combi40_val.parquet"
    test_data_source: "/cmnfs/proj/CSD_pred/seitz_datasets/groundtruth_data_choices_Nov26/one_seq_per_raw/repo_csd_combi40_test.parquet"
    shuffle: True       # dlomix only shuffles the training data (new order every epoch), never the validation data
    data_format: "parquet"
    batch_size: 2048
    encoding_scheme: 'naive-mods'   # otherwise all modifications are removed, but we want to keep stuff like ox or cam
    dataset_type: "pt"
    dataset_columns_to_keep: ['PXD_id', 'raw_file', 'modified_sequence', 'dominant_cs', 'number_diff_cs']  # to be able to map tables back to each other
model:
    embedding_output_dim: 64
    num_heads: 4
    ff_dim: 256
    transformer_dropout: 0.1
    num_transformer_layers: 6
    num_charges: 6
    model_flavour: "relative"       # "relative", "dominant", "observed"
    output_normalization: "entmax15"   # logits -> probabilities ("entmax15" or "softmax"), used by loss, validation, inference & calibration
    scalar_meta_features_count: 0    # 0 or 4; if not 0, their names (containing "_scaled") must be in model_feature
    categorical_meta_feat_nr_cat: [41]    # PID only; [41, 1309] for PID & RID; [8, 8, 12] for categorical exp. features or None; if not None, their names (containing "_int_categ") must be in model_feature (same order)
    metadata_embedding_dim: 6
    meta_integration_way: "pre_transf_concat"    # default is "pre_transf_concat", other options: "pre_transf_mult" or None
shared_of_data_n_model:
    max_seq_len: 40     # max. peptide length in residues; dlomix adds the 2 terminus tokens on top (encoded width: 42). Longer peptides are dropped from train & val.
    alphabet: null      # learned by dlomix from train & val; the learned one is written to config_updated.yaml
shared_of_data_n_training:
    sequence_column: "proforma"
    label_column: "csd_vector"
    model_features: [   # these MUST NOT be contained in dataset_columns_to_keep
        #"flow_rate_scaled", "voltage_scaled", "gradient_length_scaled", "temperature_scaled",
        #'experiment_type_int_categ', 'instrument_int_categ', 'MQ_version_int_categ',
        "PXD_id_int_categ",   # PID only
        #"PXD_id_int_categ", "raw_file_int_categ",   # PID & RID
    ]
optimizer:
    lr: 0.001
    betas: [0.9, 0.98]
    eps: 1.0e-09
loss:
    loss_method: "cosine_loss"  # optional; w/o it: the default CSD loss setting = cosine loss w/ gradual multi-CS weighting x2 (loss_utils.DEFAULT_CSD_LOSS, chosen in the CSD loss screen)
    loss_params:
        reduction: "none"
        # the following params are only relevant for some tested losses
        #scale_factor: 100
        # combined loss (loss_method: "weighted_sum_loss"): sum_i w_i * L_i / scale_i, weights normalized to sum 1;
        # scale = typical size of the loss (see loss_utils.weighted_sum_loss_criterion()), all terms share the output normalization
        #terms:
        #    - {loss_method: "soft_cross_entropy_loss", weight: 1, scale: 0.10}
        #    - {loss_method: "wasserstein_loss", weight: 1, scale: 0.072}
    loss_percentile_excl_from_mean: None   # default is None, format 0.03 for 3%; drop x % of the worst predictions before mean train loss calc. per batch
    return_trimmed: False   # saves the trimmed training samples per epoch
    multi_cs_weight: 2   # CSD only (default setting: 2 w/ multimodal_weighting True): loss weight of sequences w/ a multi-CS label relative to single-CS ones (weighted mean); 1 = none (also w/ multimodal_weighting). Multi-CS share of the loss (combi40 training data, 23 % multi-CS): 2 -> 37 %, 3.4 -> 50 %, 4 -> 54 %, 8 -> 70 %
    multimodal_weighting: True   # CSD only, gradual: labels w/ n CSs get multi_cs_weight * (n - 1) (2 CSs: w, 3 CSs: 2w, 4 CSs: 3w, ...; single-CS: 1). Multi-CS share of the loss (combi40: 21.5 % 2-CS, 1.1 % 3-CS labels): w = 2 -> 38 %, 3.2 -> 50 %, 4 -> 55 %, 8 -> 71 %
training:
    seed: 42    # used for all random number generators
    number_of_epochs: 100
    # CSD: the early stopper & ReduceLROnPlateau monitor val_rps_macro = 1/2 * (RPS single-CS + RPS multi-CS) on the whole validation set (lower = better), the same for every loss
    early_stopper:
        patience: 12   #(2 × (scheduler patience + 1))
        min_delta: 0.001   # relative: the monitored validation score must improve by >= 0.1 % to reset the patience; the best model state is kept regardless
    warmup:   # linear LR increase per batch before the lr_scheduler takes over; remove to disable
        epochs: 3
        start_factor: 0.01
    lr_scheduler: "ReduceLROnPlateau"   # options: "ReduceLROnPlateau", "CyclicLR"
    lf_scheduler_params:
        # ReduceLROnPlateau (mode is set by the training script: "min" for val_rps_macro of CSD models) params:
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

STATUS=$?   # exit code of the training (/usr/bin/time passes it on)
echo "job done"
exit $STATUS   # != 0: SLURM state FAILED (not COMPLETED)
