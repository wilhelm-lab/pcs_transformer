"""Utility functions for configuration handling, e.g. loading and parsing yaml config files, saving config files, etc.

Author: Ayla Schröder
"""

from pathlib import Path

import yaml
from dlomix.constants import ALPHABET_NAIVE_MODS, ALPHABET_UNMOD, PTMS_ALPHABET


def load_n_parse_config(config_path: str) -> dict:
    """Load and parse a yaml config file.

    Unfortunately Paths are transformed back to str when passing config through wandb :/

    Args:
        config_path (Path): path to the yaml config file.
    Returns:
        config (dict): loaded and parsed config as nested dict.
    """

    # load config
    with open(str(config_path), "r", encoding="utf-8") as stream:
        try:
            config = yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            print(exc)

    # this is added for later tracking & reconstruction purposes
    if not "script_path" in config["general"]:
        config["general"]["script_path"] = Path(__file__)

    # adjust & update / typecast config parameters
    if config["shared_of_data_n_training"]["model_features"] == "None":
        config["shared_of_data_n_training"]["model_features"] = None

    if config["model"]["categorical_meta_feat_nr_cat"] == "None":
        config["model"]["categorical_meta_feat_nr_cat"] = None

    config["model"]["metadata_embedding_dim"] = int(
        config["model"]["metadata_embedding_dim"]
    )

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

    return config
