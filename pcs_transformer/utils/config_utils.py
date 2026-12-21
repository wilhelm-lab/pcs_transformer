"""Configuration handling: loading & parsing yaml config files & building the model & dataset kwargs from them.

Author: Ayla Schröder
"""

from pathlib import Path

import yaml
from dlomix.constants import ALPHABET_NAIVE_MODS, ALPHABET_UNMOD, PTMS_ALPHABET

from ..model.output_normalization import DEFAULT_CSD_OUTPUT_NORMALIZATION, canonical_output_normalization

# config_updated.yaml (dumped via yaml.dump() after a training run) round-trips a few Python
# objects - e.g. optimizer.betas as a tuple, general.script_path as a pathlib.Path - using
# PyYAML's !!python/... tags, which yaml.safe_load() refuses to construct by default. Rather than
# switching to the unsafe/full loader (arbitrary object construction), register constructors for
# just these two known, harmless tags so yaml.safe_load() can keep being used everywhere else.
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
    return config["shared_of_data_n_model"]["max_seq_len"]


def load_n_parse_config(config_path: str) -> dict:
    """Load and parse a yaml config file.

    Unfortunately Paths are transformed back to str when passing config through wandb :/

    A relative `general > output_dir` is resolved relative to the dir of the config file, e.g. `output_dir: .` in the
    config_updated.yaml of a model downloaded from the Hugging Face Hub: the model's files (known_pids.csv, ...) are
    found next to the config, independent of the working dir.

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

    # relative output dir: relative to the config file (absolute ones, as written by the training scripts, unchanged)
    output_dir = (config.get("general") or {}).get("output_dir")
    if output_dir and not Path(output_dir).is_absolute():
        config["general"]["output_dir"] = str((Path(config_path).parent / output_dir).resolve())

    print(f"MODEL FLAVOUR: {config['model'].get('model_flavour')}")

    if config["model"].get("model_flavour") == "observed":
        raise NotImplementedError(
            "model_flavour 'observed' is only partially implemented (final activation & loss exist, but metrics, "
            "PID calibration and inference are not) - not usable yet."
        )

    # legacy_architecture: true = model w/o padding mask, which can't be loaded; config_updated.yaml files may contain
    # legacy_architecture: false
    if config["model"].pop("legacy_architecture", False):
        raise ValueError(f"{config_path}: models w/ legacy_architecture can't be loaded, retrain the model")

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

    resolve_default_csd_loss(config)
    # configs w/o a top-level "loss" section: nothing to parse
    if "loss" in config:
        # no trimming: key missing, null or "None"
        trim_percentile = config["loss"].get("loss_percentile_excl_from_mean")
        config["loss"]["loss_percentile_excl_from_mean"] = (
            None if trim_percentile in (None, "None") else float(trim_percentile)
        )
        resolve_multi_cs_weight(config)

    resolve_output_normalization(config)

    return config


def resolve_default_csd_loss(config: dict) -> None:
    """CSD (relative) models w/o loss > loss_method (in place): the default CSD loss setting
    (loss_utils.DEFAULT_CSD_LOSS = cosine loss w/ gradual multi-CS weighting x2): loss_method cosine_loss &
    multi_cs_weight 2 / multimodal_weighting True where not given.
    A missing loss section is created (loss_params reduction "none", no trimming). The output
    normalization defaults to entmax15 anyway (resolve_output_normalization()).

    Configs w/ a loss_method are not changed: there, missing multi_cs_weight / multimodal_weighting keep meaning 1 /
    False (no weighting), as for all models trained before these defaults (they all have a loss_method).

    Author: Ayla Schröder
    """
    from .loss_utils import (  # loss_utils imports the losses, keep config_utils light
        DEFAULT_CSD_LOSS,
        DEFAULT_CSD_MULTI_CS_WEIGHT,
        DEFAULT_CSD_MULTIMODAL_WEIGHTING,
    )

    if config["model"].get("model_flavour") != "relative":
        return
    if config.get("loss") is None:
        config["loss"] = {"loss_params": {"reduction": "none"}, "loss_percentile_excl_from_mean": None}
    loss = config["loss"]
    if loss.get("loss_method") not in (None, "None"):
        return
    loss["loss_method"] = DEFAULT_CSD_LOSS
    if loss.get("multi_cs_weight") in (None, "None"):
        loss["multi_cs_weight"] = DEFAULT_CSD_MULTI_CS_WEIGHT
    if loss.get("multimodal_weighting") is None:
        loss["multimodal_weighting"] = DEFAULT_CSD_MULTIMODAL_WEIGHTING
    print(
        f"no loss_method given: default CSD loss {loss['loss_method']}, multi_cs_weight {loss['multi_cs_weight']}, "
        f"multimodal_weighting {loss['multimodal_weighting']}"
    )


def resolve_multi_cs_weight(config: dict) -> None:
    """Parse & check loss > multi_cs_weight in place: the loss weight of sequences w/ a multi-CS label relative to
    single-CS ones (CSD models); w/ loss > multimodal_weighting gradual by the number of CSs (see
    loss_utils.multi_cs_sample_weights()). Missing, null or "None": 1.0 = no weighting (also w/ multimodal_weighting),
    as in all configs before the key existed.

    Raises:
        ValueError: weight <= 0, or weight != 1 for a non-CSD (relative) model (the other flavours have 1-CS labels)

    Author: Ayla Schröder
    """
    weight = config["loss"].get("multi_cs_weight")
    weight = 1.0 if weight in (None, "None") else float(weight)
    if weight <= 0:
        raise ValueError(f"loss > multi_cs_weight must be > 0, got {weight}")
    if weight != 1 and config["model"].get("model_flavour") != "relative":
        raise ValueError("loss > multi_cs_weight is only applicable to CSD (relative) models")
    config["loss"]["multi_cs_weight"] = weight


def resolve_output_normalization(config: dict) -> None:
    """Set model > output_normalization (in place), the ONE normalization logits -> probabilities used by loss,
    validation, inference & calibration (see model/output_normalization.py) & remove loss > loss_params > normalization.

    relative flavour: model > output_normalization if set; older configs only have loss_params > normalization
    ("entmax" = entmax15) or a loss tied to 1 normalization (loss_utils.FIXED_NORMALIZATION_LOSSES), else entmax15
    (the default). dominant flavour: softmax. observed flavour: None.

    Args:
        config (dict): config, modified in place

    Raises:
        ValueError: contradicting normalizations in the model & loss sections, or for the model flavour

    Author: Ayla Schröder
    """
    from .loss_utils import FIXED_NORMALIZATION_LOSSES  # loss_utils imports the losses, keep config_utils light

    flavour = config["model"].get("model_flavour")
    loss_section = config.get("loss") or {}
    loss_params = loss_section.get("loss_params") or {}
    from_model = canonical_output_normalization(config["model"].get("output_normalization"))
    from_loss = canonical_output_normalization(loss_params.pop("normalization", None))
    from_loss_method = FIXED_NORMALIZATION_LOSSES.get(loss_section.get("loss_method"))

    if flavour == "relative":
        candidates = {n for n in (from_model, from_loss, from_loss_method) if n is not None}
        if len(candidates) > 1:
            raise ValueError(
                f"contradicting output normalizations: model {from_model!r}, loss_params {from_loss!r}, "
                f"loss_method {loss_section.get('loss_method')!r} ({from_loss_method!r})"
            )
        config["model"]["output_normalization"] = candidates.pop() if candidates else DEFAULT_CSD_OUTPUT_NORMALIZATION
    elif flavour == "dominant":
        if from_model not in (None, "softmax"):
            raise ValueError(f"dominant CS models use softmax (cross entropy), not {from_model!r}")
        config["model"]["output_normalization"] = "softmax"
    else:
        config["model"]["output_normalization"] = None


def model_kwargs_from_config(config: dict) -> dict:
    """Build kwargs for PrecursorChargeStateTransformerEncoder(**...) from a parsed config.

    Args:
        config (dict): config as returned by load_n_parse_config.
    Returns:
        dict: kwargs ready to unpack into PrecursorChargeStateTransformerEncoder.

    Author: Ayla Schröder
    """
    return {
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
    return {
        "sequence_column": config["shared_of_data_n_training"]["sequence_column"],
        "label_column": config["shared_of_data_n_training"]["label_column"],
        "model_features": config["shared_of_data_n_training"]["model_features"],
        "max_seq_len": config["shared_of_data_n_model"]["max_seq_len"],
        "alphabet": config["shared_of_data_n_model"]["alphabet"],
        "encoding_scheme": config["data"]["encoding_scheme"],
        "dataset_type": config["data"]["dataset_type"],
        "data_format": config["data"]["data_format"],
        "batch_size": config["data"]["batch_size"],
    }
