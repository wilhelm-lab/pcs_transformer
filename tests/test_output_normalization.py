"""Tests of the output normalization: the model setting & its resolution from (older) configs."""

import pytest
import torch
from entmax import entmax15

from pcs_transformer import PrecursorChargeStateTransformerEncoder
from pcs_transformer.utils import *  # noqa: F401,F403  (the star import must work: __all__ w/o undefined names)
from pcs_transformer.utils import resolve_output_normalization

MODEL_KWARGS = dict(max_seq_len=10, num_charges=6, alphabet={"-": 0, "A": 1, "K": 2})
LOGITS = torch.randn(8, 6)


def test_model_to_probabilities():
    model = PrecursorChargeStateTransformerEncoder(**MODEL_KWARGS, model_flavour="relative")
    assert model.output_normalization == "entmax15"  # default
    assert torch.allclose(model.to_probabilities(LOGITS), entmax15(LOGITS, dim=-1))
    model = PrecursorChargeStateTransformerEncoder(
        **MODEL_KWARGS, model_flavour="relative", output_normalization="softmax"
    )
    assert torch.allclose(model.to_probabilities(LOGITS), torch.softmax(LOGITS, -1))
    assert (
        PrecursorChargeStateTransformerEncoder(**MODEL_KWARGS, model_flavour="dominant").output_normalization
        == "softmax"
    )
    with pytest.raises(ValueError):
        PrecursorChargeStateTransformerEncoder(
            **MODEL_KWARGS, model_flavour="dominant", output_normalization="entmax15"
        )


def _config(flavour, model_norm=None, loss_norm=None, loss_method=None):
    config = {"model": {"model_flavour": flavour}, "loss": {"loss_params": {"reduction": "none"}}}
    if model_norm is not None:
        config["model"]["output_normalization"] = model_norm
    if loss_norm is not None:
        config["loss"]["loss_params"]["normalization"] = loss_norm
    if loss_method is not None:
        config["loss"]["loss_method"] = loss_method
    return config


@pytest.mark.parametrize(
    "config, expected",
    [
        (_config("relative"), "entmax15"),
        (_config("relative", loss_norm="entmax"), "entmax15"),  # older configs
        (_config("relative", loss_norm="softmax"), "softmax"),
        (_config("relative", loss_norm="None", loss_method="soft_cross_entropy_loss"), "softmax"),
        (_config("relative", model_norm="softmax", loss_method="rps_loss"), "softmax"),
        (_config("relative", model_norm="entmax15", loss_norm="entmax"), "entmax15"),
        (_config("dominant"), "softmax"),
    ],
)
def test_resolve_output_normalization(config, expected):
    resolve_output_normalization(config)
    assert config["model"]["output_normalization"] == expected
    assert "normalization" not in config["loss"]["loss_params"]


@pytest.mark.parametrize(
    "config",
    [
        _config("relative", model_norm="softmax", loss_norm="entmax"),
        _config("relative", model_norm="entmax15", loss_method="soft_cross_entropy_loss"),
        _config("dominant", model_norm="entmax15"),
    ],
)
def test_resolve_output_normalization_conflicts(config):
    with pytest.raises(ValueError):
        resolve_output_normalization(config)


# ---------------- loss > multi_cs_weight (config)
@pytest.mark.parametrize("value, expected", [(None, 1.0), ("None", 1.0), (4, 4.0), ("2.5", 2.5)])
def test_resolve_multi_cs_weight(value, expected):
    from pcs_transformer.utils.config_utils import resolve_multi_cs_weight

    config = _config("relative")
    if value is not None:
        config["loss"]["multi_cs_weight"] = value
    resolve_multi_cs_weight(config)
    assert config["loss"]["multi_cs_weight"] == expected


@pytest.mark.parametrize(
    "flavour, weight, multimodal",
    [("relative", 0, False), ("dominant", 2, False), ("dominant", 2, True)],
)
def test_resolve_multi_cs_weight_rejects(flavour, weight, multimodal):
    from pcs_transformer.utils.config_utils import resolve_multi_cs_weight

    config = _config(flavour)
    config["loss"].update(multi_cs_weight=weight, multimodal_weighting=multimodal)
    with pytest.raises(ValueError):
        resolve_multi_cs_weight(config)
