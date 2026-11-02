"""Utility functions for configuration handling, e.g. loading and parsing yaml config files, saving config files, etc.

Author: Ayla Schröder
"""

import importlib.util
from pathlib import Path

import yaml
from dlomix.constants import ALPHABET_NAIVE_MODS, ALPHABET_UNMOD, PTMS_ALPHABET

# config_updated.yaml (dumped via yaml.dump() after a training run) round-trips a few Python
# objects - e.g. optimizer.betas as a tuple, general.script_path as a pathlib.Path - using
# PyYAML's !!python/... tags, which yaml.safe_load() refuses to construct by default. Rather than
# switching to the unsafe/full loader (arbitrary object construction), register constructors for
# just these two known, harmless tags so yaml.safe_load() can keep being used everywhere else.
# dlomix >= 0.3 pads to max_seq_len + 2 (terminus tokens), older versions to max_seq_len
_DLOMIX_MAX_SEQ_LEN_EXCL_TERMINI = importlib.util.find_spec("dlomix.data.processing.chain") is not None

yaml.SafeLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
)
yaml.SafeLoader.add_constructor(
    "tag:yaml.org,2002:python/object/apply:pathlib.PosixPath",
    lambda loader, node: Path(*loader.construct_sequence(node)),
)


def max_residues_from_config(config: dict) -> int:
    """Longest peptide (in residues, excl. terminus tokens) a model of this config can predict.

    Args:
        config (dict): config as returned by load_n_parse_config.
    Returns:
        int: maximum number of residues.

    Author: Ayla Schröder
    """
    max_seq_len = config["shared_of_data_n_model"]["max_seq_len"]
    return max_seq_len - 2 if config["model"].get("legacy_architecture", True) else max_seq_len


def load_n_parse_config(config_path: str) -> dict:
    """Load and parse a yaml config file.

    Unfortunately Paths are transformed back to str when passing config through wandb :/

    Args:
        config_path (Path): path to the yaml config file.
    Returns:
        config (dict): loaded and parsed config as nested dict.

    Author: Ayla Schröder
    """

    # load config
    with open(str(config_path), "r", encoding="utf-8") as stream:
        try:
            config = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            print(exc)

    print(f"MODEL FLAVOUR: {config['model'].get('model_flavour')}")

    if config["model"].get("model_flavour") == "observed":
        raise NotImplementedError(
            "model_flavour 'observed' is only partially implemented (final activation & loss exist, but metrics, "
            "PID calibration and inference are not) - not usable yet."
        )

    # backwards compatibility: configs from before the shared_of_data_n_training split
    # kept sequence_column / label_column / model_features directly under "data" instead.
    # .pop() (not copy) so "data" and "shared_of_data_n_training" never both define the same
    # key - get_data() unpacks both of them into ChargeStateDataset(**config.data,
    # **config.shared_of_data_n_training, ...), which would TypeError on a duplicate key.
    if "shared_of_data_n_training" not in config:
        config["shared_of_data_n_training"] = {
            "sequence_column": config["data"].pop("sequence_column", None),
            "label_column": config["data"].pop("label_column", None),
            "model_features": config["data"].pop("model_features", None),
        }

    # adjust & update / typecast config parameters
    if config["shared_of_data_n_training"]["model_features"] == "None":
        config["shared_of_data_n_training"]["model_features"] = None

    if config["model"]["categorical_meta_feat_nr_cat"] == "None":
        config["model"]["categorical_meta_feat_nr_cat"] = None

    config["model"]["metadata_embedding_dim"] = int(config["model"]["metadata_embedding_dim"])

    if config["model"]["meta_integration_way"] == "None":
        config["model"]["meta_integration_way"] = None

    vocab_param = config["shared_of_data_n_model"]["alphabet"]
    if vocab_param in (None, "None"):
        config["shared_of_data_n_model"]["alphabet"] = None  # learned by dlomix from the data during training
    elif vocab_param == "PTMS_ALPHABET":
        config["shared_of_data_n_model"]["alphabet"] = PTMS_ALPHABET  # the dlomix constant
    elif vocab_param == "ALPHABET_UNMOD":
        config["shared_of_data_n_model"]["alphabet"] = ALPHABET_UNMOD  # the dlomix constant
    elif vocab_param == "ALPHABET_NAIVE_MODS":
        config["shared_of_data_n_model"]["alphabet"] = ALPHABET_NAIVE_MODS  # the dlomix constant
    elif isinstance(vocab_param, dict):
        # self-defined alphabet provided --> dict can stay as it is, but print to make sure user knows
        print(f"self-defined alphabet provided: {vocab_param}")
    else:
        raise ValueError(f"can't handle provided value for parameter shared_of_data_n_model > alphabet {vocab_param}")

    config["optimizer"]["betas"] = tuple(config["optimizer"]["betas"])

    if config["training"]["metric_list"] == "None":
        config["training"]["metric_list"] = None

    # older configs (e.g. before per-loss-method params were introduced) have no top-level
    # "loss" section at all
    if "loss" in config:
        if (
            "normalization" in config["loss"]["loss_params"]
            and config["loss"]["loss_params"]["normalization"] == "None"
        ):
            config["loss"]["loss_params"]["normalization"] = None

        # no trimming: key missing, null or "None"
        trim_percentile = config["loss"].get("loss_percentile_excl_from_mean")
        config["loss"]["loss_percentile_excl_from_mean"] = (
            None if trim_percentile in (None, "None") else float(trim_percentile)
        )

    return config


def model_kwargs_from_config(config: dict) -> dict:
    """Build kwargs for PrecursorChargeStateTransformerEncoder(**...) from a parsed config.

    Args:
        config (dict): config as returned by load_n_parse_config.
    Returns:
        dict: kwargs ready to unpack into PrecursorChargeStateTransformerEncoder.

    Author: Ayla Schröder
    """
    return {
        # models trained before this key existed need the architecture they were trained with
        "legacy_architecture": True,
        **config["model"],
        "max_seq_len": config["shared_of_data_n_model"]["max_seq_len"],
        "alphabet": config["shared_of_data_n_model"]["alphabet"],
    }


def dataset_kwargs_from_config(config: dict) -> dict:
    """Build kwargs for ChargeStateDataset(**...) from a parsed config.

    Excludes call-specific args (test_data_source, dataset_columns_to_keep, and any batch_size
    override) which callers supply separately.

    Args:
        config (dict): config as returned by load_n_parse_config.
    Returns:
        dict: kwargs ready to unpack into ChargeStateDataset, alongside test_data_source /
            dataset_columns_to_keep.

    Author: Ayla Schröder
    """
    max_seq_len = config["shared_of_data_n_model"]["max_seq_len"]
    # legacy models: max_seq_len incl. the 2 terminus tokens, in dlomix >= 0.3 it's excl. them
    if config["model"].get("legacy_architecture", True) and _DLOMIX_MAX_SEQ_LEN_EXCL_TERMINI:
        max_seq_len -= 2

    return {
        "sequence_column": config["shared_of_data_n_training"]["sequence_column"],
        "label_column": config["shared_of_data_n_training"]["label_column"],
        "model_features": config["shared_of_data_n_training"]["model_features"],
        "max_seq_len": max_seq_len,
        "alphabet": config["shared_of_data_n_model"]["alphabet"],
        "encoding_scheme": config["data"]["encoding_scheme"],
        "dataset_type": config["data"]["dataset_type"],
        "data_format": config["data"]["data_format"],
        "batch_size": config["data"]["batch_size"],
    }
