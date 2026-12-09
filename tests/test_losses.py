"""Tests of the CSD losses (custom_losses) & their initialization (loss_utils.initialize_loss_criterion)."""

import pytest
import torch
import torch.nn.functional as F
from entmax import entmax15, entmax15_loss

from pcs_transformer.utils import initialize_loss_criterion
from pcs_transformer.utils.custom_losses import (
    AdjustedMAELoss,
    AdjustedMSELoss,
    CosineLoss,
    Entmax15FenchelYoungLoss,
    RootCosineDistance,
    RPSLoss,
    SoftCrossEntropyLoss,
    WassersteinLoss,
)
from pcs_transformer.utils.evaluation_utils import hellinger_distance, ranked_probability_score, wasserstein_1

torch.manual_seed(0)
Z = torch.randn(64, 6, dtype=torch.float64) * 2  # logits
_q = torch.softmax(torch.randn(64, 6, dtype=torch.float64) * 3, -1)
_q = torch.where(_q < 0.05, 0.0, _q)
Q = _q / _q.sum(-1, keepdim=True)  # sparse soft labels
ONEHOT = F.one_hot(torch.randint(0, 6, (64,)), 6).double()


# ---------------- entmax15 Fenchel-Young loss
def test_fy_equals_entmax_package_for_onehot_labels():
    assert torch.allclose(Entmax15FenchelYoungLoss("none")(Z, ONEHOT), entmax15_loss(Z, ONEHOT.argmax(-1)), atol=1e-9)


def test_fy_gradient_is_p_minus_q():
    z = Z.clone().requires_grad_(True)
    Entmax15FenchelYoungLoss("sum")(z, Q).backward()
    assert torch.allclose(z.grad, entmax15(Z, dim=-1) - Q, atol=1e-9)
    assert torch.autograd.gradcheck(lambda x: Entmax15FenchelYoungLoss("sum")(x, Q), (Z.clone().requires_grad_(True),))


def test_fy_gradient_for_a_cs_predicted_as_zero():
    """entmax15 one-hot on CS 2, label 0.6 / 0.4 on CS 2 / 3: the FY loss still pushes the CS 3 logit up"""
    z = torch.tensor([[-3.0, 3.0, -1.0, -3.0, -3.0, -3.0]], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([[0, 0.6, 0.4, 0, 0, 0]], dtype=torch.float64)
    Entmax15FenchelYoungLoss("sum")(z, q).backward()
    assert z.grad[0, 2] < 0


def test_fy_nonnegative_and_zero_at_target():
    fy = Entmax15FenchelYoungLoss("none")
    assert (fy(Z, Q) >= -1e-12).all()
    assert fy(Z, entmax15(Z, dim=-1)).abs().max() < 1e-9


# ---------------- MSE & MAE
@pytest.mark.parametrize("cls", [AdjustedMSELoss, AdjustedMAELoss])
@pytest.mark.parametrize("scale", [1, 100])
def test_mse_mae_reductions_consistent(cls, scale):
    none, mean, total = (cls(r, "entmax15", scale_factor=scale)(Z, Q) for r in ("none", "mean", "sum"))
    assert none.shape == (64,)
    assert torch.allclose(none.mean(), mean) and torch.allclose(none.sum(), total)


def test_mse_mae_values_upscaling_and_no_masking():
    p = torch.softmax(Z, -1)
    assert torch.allclose(AdjustedMSELoss("none", "softmax")(Z, Q), ((p - Q) ** 2).mean(-1))
    assert torch.allclose(AdjustedMSELoss("none", "softmax", scale_factor=100)(Z, Q), 1e4 * ((p - Q) ** 2).mean(-1))
    assert torch.allclose(AdjustedMAELoss("none", "softmax", scale_factor=100)(Z, Q), 100 * (p - Q).abs().mean(-1))
    with pytest.raises(TypeError):
        AdjustedMSELoss("none", "softmax", masking=True)


# ---------------- cosine, soft CE
def test_cosine_uses_normalization():
    perfect = torch.log(torch.tensor([[1e-12, 0.7, 0.3, 1e-12, 1e-12, 1e-12]], dtype=torch.float64))
    q = torch.tensor([[0, 0.7, 0.3, 0, 0, 0]], dtype=torch.float64)
    cos = CosineLoss("none", normalization="softmax")
    assert cos(perfect, q).item() < 1e-9
    assert torch.allclose(cos(Z, Q), cos(Z + 10, Q))  # invariant to shifting all logits


def test_soft_ce_is_kl_plus_label_entropy():
    ce = SoftCrossEntropyLoss("none")(Z, Q)
    log_q = torch.log(Q.clamp_min(1e-300))
    kl = (Q * (log_q - F.log_softmax(Z, -1))).where(Q > 0, 0.0).sum(-1)
    entropy = -(Q * log_q).where(Q > 0, 0.0).sum(-1)
    assert torch.allclose(ce, kl + entropy)


# ---------------- losses on probabilities = the evaluation metrics
def test_losses_on_probabilities_match_the_metrics():
    p = entmax15(Z, dim=-1)
    assert torch.allclose(RPSLoss("none", None)(p, Q), ranked_probability_score(p, Q))
    assert torch.allclose(WassersteinLoss("none", None)(p, Q), wasserstein_1(p, Q), atol=1e-6)
    # root cosine distance (exponent 0.5) = squared Hellinger distance, up to ~1e-4: the loss clamps the predictions
    # to eps = 1e-8 before the square root (finite gradient at exact zeros, e.g. of entmax15)
    assert torch.allclose(RootCosineDistance("none", None)(p, Q), hellinger_distance(p, Q) ** 2, atol=1e-3)


# ---------------- initialize_loss_criterion
def test_initialize_loss_criterion_defaults_and_normalization():
    default = initialize_loss_criterion(None, {}, "relative")  # default CSD loss: cosine w/ entmax15
    assert type(default).__name__ == "CosineLoss" and default.norm_fn.func is entmax15
    cos = initialize_loss_criterion("cosine_loss", {"reduction": "none"}, "relative", output_normalization="softmax")
    assert cos.norm_fn is not None
    assert type(initialize_loss_criterion(None, {}, "dominant")).__name__ == "CrossEntropyLoss"


@pytest.mark.parametrize(
    "loss, params, normalization",
    [
        ("soft_cross_entropy_loss", {}, "entmax15"),  # softmax-only loss
        ("entmax15_fy_loss", {}, "softmax"),  # entmax15-only loss
        ("rps_loss", {"normalization": "softmax"}, "entmax15"),  # contradicting loss_params
    ],
)
def test_initialize_loss_criterion_rejects_mismatches(loss, params, normalization):
    with pytest.raises(ValueError):
        initialize_loss_criterion(loss, {"reduction": "none", **params}, "relative", normalization)


def test_initialize_loss_criterion_accepts_matches():
    initialize_loss_criterion("entmax15_fy_loss", {"reduction": "none"}, "relative", "entmax15")
    initialize_loss_criterion("soft_cross_entropy_loss", {"reduction": "none"}, "relative", "softmax")
    # identical normalization in loss_params (legacy alias "entmax") is tolerated
    initialize_loss_criterion("rps_loss", {"reduction": "none", "normalization": "entmax"}, "relative", "entmax15")


def test_initialize_loss_criterion_rejects_unknown_losses():
    with pytest.raises(NotImplementedError):
        initialize_loss_criterion("unknown_loss", {"reduction": "none"}, "relative", "softmax")


# ---------------- multi-CS weighting (calc_mean_loss)
def test_multi_cs_weight_is_a_weighted_mean():
    from pcs_transformer.utils.loss_utils import calc_mean_loss, multi_cs_sample_weights

    label = torch.tensor([[0, 1.0, 0, 0, 0, 0], [0, 0.6, 0.4, 0, 0, 0], [0, 0, 1.0, 0, 0, 0]], dtype=torch.float64)
    criterion = AdjustedMSELoss("none", "softmax")
    z = torch.randn(3, 6, dtype=torch.float64)
    per_sample = criterion(z, label)
    # 1 = no weighting: the plain mean, no weights
    assert multi_cs_sample_weights(label) is None
    assert torch.allclose(calc_mean_loss(z, label, criterion)[0], per_sample.mean())
    # w = 4: the multi-CS sample (row 1) counts 4x
    weights = multi_cs_sample_weights(label, multi_cs_weight=4)
    assert weights.tolist() == [1, 4, 1]
    expected = (per_sample * torch.tensor([1, 4, 1.0], dtype=torch.float64)).sum() / 6
    assert torch.allclose(calc_mean_loss(z, label, criterion, multi_cs_weight=4)[0], expected)


@pytest.mark.parametrize("kwargs", [dict(multi_cs_weight=0), dict(multi_cs_weight=-1, multimodal_weighting=True)])
def test_multi_cs_weight_rejects_invalid(kwargs):
    from pcs_transformer.utils.loss_utils import multi_cs_sample_weights

    with pytest.raises(ValueError):
        multi_cs_sample_weights(ONEHOT, **kwargs)


def test_multi_cs_weight_needs_per_sample_losses():
    from pcs_transformer.utils.loss_utils import calc_mean_loss

    with pytest.raises(ValueError):
        calc_mean_loss(Z, Q, AdjustedMSELoss("mean", "softmax"), multi_cs_weight=2)


def test_multimodal_weighting_is_gradual():
    from pcs_transformer.utils.loss_utils import multi_cs_sample_weights

    label = torch.tensor(
        [
            [0, 1.0, 0, 0, 0, 0],  # 1 CS
            [0, 0.98, 0.02, 0, 0, 0],  # 2 CSs (a small CS counts fully)
            [0, 0.5, 0.3, 0.2, 0, 0],  # 3 CSs
            [0.1, 0.4, 0.3, 0.2, 0, 0],  # 4 CSs
        ],
        dtype=torch.float64,
    )
    assert multi_cs_sample_weights(label, multimodal_weighting=True, multi_cs_weight=4).tolist() == [1, 4, 8, 12]
    # w = 1: no weighting, also w/ multimodal_weighting (& no per-sample losses needed)
    assert multi_cs_sample_weights(label, multimodal_weighting=True) is None
    from pcs_transformer.utils.loss_utils import calc_mean_loss

    loss, _ = calc_mean_loss(Z[:4], label, AdjustedMSELoss("mean", "softmax"), multimodal_weighting=True)
    assert torch.allclose(loss, AdjustedMSELoss("mean", "softmax")(Z[:4], label))
    assert multi_cs_sample_weights(label, multi_cs_weight=4).tolist() == [1, 4, 4, 4]


# ---------------- combined loss (weighted sum)
def _weighted_sum(terms, normalization="softmax", reduction="none"):
    return initialize_loss_criterion(
        "weighted_sum_loss", {"reduction": reduction, "terms": terms}, "relative", normalization
    )


def test_weighted_sum_loss_value():
    terms = [
        {"loss_method": "soft_cross_entropy_loss", "weight": 1, "scale": 0.1},
        {"loss_method": "wasserstein_loss", "weight": 3, "scale": 0.07},
    ]
    combined = _weighted_sum(terms)
    expected = 0.25 * SoftCrossEntropyLoss("none")(Z, Q) / 0.1 + 0.75 * WassersteinLoss("none", "softmax")(Z, Q) / 0.07
    assert torch.allclose(combined(Z, Q), expected)
    assert torch.allclose(_weighted_sum(terms, reduction="mean")(Z, Q), expected.mean())
    # entmax15 terms get the output normalization of the model, term loss_params are passed on
    combined = _weighted_sum(
        [
            {"loss_method": "entmax15_fy_loss", "scale": 0.05},
            {"loss_method": "mse_loss", "scale": 1.0, "loss_params": {"scale_factor": 100}},
        ],
        normalization="entmax15",
    )
    fy, mse = Entmax15FenchelYoungLoss("none")(Z, Q), AdjustedMSELoss("none", "entmax15", 100)(Z, Q)
    expected = 0.5 * fy / 0.05 + 0.5 * mse
    assert torch.allclose(combined(Z, Q), expected)


def test_weighted_sum_loss_with_multi_cs_weight():
    from pcs_transformer.utils.loss_utils import calc_mean_loss

    combined = _weighted_sum(
        [{"loss_method": "cosine_loss", "scale": 0.03}, {"loss_method": "rps_loss", "scale": 0.03}]
    )
    loss, _ = calc_mean_loss(Z, Q, combined, multi_cs_weight=4)
    assert loss.ndim == 0 and torch.isfinite(loss)


@pytest.mark.parametrize(
    "terms, normalization",
    [
        ([{"loss_method": "rps_loss", "scale": 0.03}], "softmax"),  # 1 term
        ([{"loss_method": "rps_loss"}, {"loss_method": "cosine_loss", "scale": 0.03}], "softmax"),  # no scale
        (  # soft CE needs softmax
            [{"loss_method": "soft_cross_entropy_loss", "scale": 0.1}, {"loss_method": "rps_loss", "scale": 0.03}],
            "entmax15",
        ),
        (  # no CSD loss
            [{"loss_method": "cross_entropy_loss", "scale": 1}, {"loss_method": "rps_loss", "scale": 0.03}],
            "softmax",
        ),
        (  # unknown key
            [{"loss_method": "rps_loss", "scale": 0.03, "factor": 2}, {"loss_method": "cosine_loss", "scale": 1}],
            "softmax",
        ),
        ([{"loss_method": "rps_loss", "scale": -1}, {"loss_method": "cosine_loss", "scale": 1}], "softmax"),
    ],
)
def test_weighted_sum_loss_rejects_invalid(terms, normalization):
    with pytest.raises(ValueError):
        _weighted_sum(terms, normalization)


def test_weighted_sum_loss_only_for_csd_models():
    with pytest.raises(ValueError):
        initialize_loss_criterion(
            "weighted_sum_loss",
            {"terms": [{"loss_method": "rps_loss", "scale": 1}, {"loss_method": "cosine_loss", "scale": 1}]},
            "dominant",
        )


# ---------------- default CSD loss setting (config_utils.resolve_default_csd_loss())
@pytest.mark.parametrize(
    "loss, expected",
    [
        (None, ("cosine_loss", 2.0, True)),  # no loss section: default setting
        ({"loss_params": {"reduction": "none"}}, ("cosine_loss", 2.0, True)),  # no loss_method: default setting
        ({"loss_method": None, "multi_cs_weight": 4}, ("cosine_loss", 4, True)),  # given weighting is kept
        # w/ a loss_method (all trained models): nothing changes, missing weighting keys stay "no weighting"
        ({"loss_method": "rps_loss", "multimodal_weighting": False}, ("rps_loss", None, False)),
        ({"loss_method": "cosine_loss"}, ("cosine_loss", None, None)),
    ],
)
def test_resolve_default_csd_loss(loss, expected):
    from pcs_transformer.utils import resolve_default_csd_loss

    config = {"model": {"model_flavour": "relative"}, **({"loss": loss} if loss is not None else {})}
    resolve_default_csd_loss(config)
    got = config["loss"]
    assert (got["loss_method"], got.get("multi_cs_weight"), got.get("multimodal_weighting")) == expected


def test_resolve_default_csd_loss_other_flavours_unchanged():
    from pcs_transformer.utils import resolve_default_csd_loss

    config = {"model": {"model_flavour": "dominant"}, "loss": {"loss_params": {"reduction": "none"}}}
    resolve_default_csd_loss(config)
    assert "loss_method" not in config["loss"] and "multi_cs_weight" not in config["loss"]
