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
from pcs_transformer.utils.loss_utils import available_losses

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


# ---------------- cosine, soft CE, removed losses
def test_cosine_uses_normalization():
    perfect = torch.log(torch.tensor([[1e-12, 0.7, 0.3, 1e-12, 1e-12, 1e-12]], dtype=torch.float64))
    q = torch.tensor([[0, 0.7, 0.3, 0, 0, 0]], dtype=torch.float64)
    cos = CosineLoss("none", normalization="softmax")
    assert cos(perfect, q).item() < 1e-9
    assert torch.allclose(cos(Z, Q), cos(Z + 10, Q))  # invariant to shifting all logits


def test_soft_ce_is_kl_plus_label_entropy_and_kl_losses_removed():
    ce = SoftCrossEntropyLoss("none")(Z, Q)
    log_q = torch.log(Q.clamp_min(1e-300))
    kl = (Q * (log_q - F.log_softmax(Z, -1))).where(Q > 0, 0.0).sum(-1)
    entropy = -(Q * log_q).where(Q > 0, 0.0).sum(-1)
    assert torch.allclose(ce, kl + entropy)
    for name in ("kl_div_loss", "kl_mse_loss", "kl_root_cos_loss"):
        assert name not in available_losses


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
    rps = initialize_loss_criterion(None, {}, "relative")
    assert type(rps).__name__ == "RPSLoss" and rps.norm_fn.func is entmax15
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
    with pytest.raises(NotImplementedError):
        initialize_loss_criterion("kl_div_loss", {"reduction": "none"}, "relative", "softmax")
