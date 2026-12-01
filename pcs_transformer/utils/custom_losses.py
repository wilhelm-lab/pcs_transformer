"""custom loss functions for charge state distributions (CSD), all w/ the reductions "mean", "sum" & "none"

All losses get the model output (logits, see PrecursorChargeStateTransformerEncoder.forward()). Losses w/ a
`normalization` parameter turn them into probability vectors first, w/ "softmax" or "entmax15". During training this is
always the output normalization of the model: loss_utils.initialize_loss_criterion() sets it from the config (model >
output_normalization), so it is never None there.
normalization=None means: no normalization, the loss gets vectors that already are probabilities. In this package that
is only the case inside RootCosineDistance, which normalizes the logits itself & hands the (root-transformed)
probability vectors to CosineLoss. Otherwise only for applying a loss directly to probability vectors outside the
training, e.g. to the predictions of another model.
Losses w/o this parameter are tied to one normalization (softmax: soft cross entropy; entmax15:
Entmax15FenchelYoungLoss).

Author: Ayla Schröder
"""

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from entmax import entmax15

from ..model.output_normalization import output_normalization_fn


def assign_normalization_fn(normalization):
    """Assign normalization function based on the specified method.

    Args:
        normalization (str or None): Normalization method: "softmax", "entmax15" ("entmax" for older configs) or None
            (no normalization, see the module docstring). See model/output_normalization.py,
            also for the missing gradient of entmax15 for CSs predicted as 0.

    Returns:
        function or None: Corresponding normalization function or None if no normalization is specified.

    Raises:
        ValueError: If an unknown normalization method is provided.
    """
    return output_normalization_fn(normalization)


def _reduce(loss_per_seq: torch.Tensor, reduction: str) -> torch.Tensor:
    """per-sequence losses -> "none" (as they are), "mean" or "sum" across the sequences"""
    if reduction == "none":
        return loss_per_seq
    if reduction == "mean":
        return loss_per_seq.mean()
    if reduction == "sum":
        return loss_per_seq.sum()
    raise ValueError(f"{reduction} is not a proper value for the reduction argument. Use none, mean or sum.")


class EuclideanDistanceLoss(nn.Module):
    """
    Euclidean Distance Loss with customizable reduction.
    Args:
        reduction (str): Specifies the reduction to apply to the output:
            - "mean": Returns mean loss.
            - "sum": Returns summed loss.
            - "none": Returns element-wise loss.
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax15" or
            None (no normalization, see the module docstring).

    Author:
        Ayla Schröder
    """

    def __init__(self, reduction, normalization):
        """Args: see the class docstring."""
        super().__init__()

        # normalization to have both tensors in probability space
        self.norm_fn = assign_normalization_fn(normalization)

        # no reduction -> per sequence output, still need class attribute
        self.reduction = reduction
        self.euclid_loss = nn.PairwiseDistance(p=2)

    def forward(self, y_pred, y_true):
        """
        Computes the euclidean distance loss and allows for reduction.

        Args:
            y_pred (torch.Tensor): Predicted values.
            y_true (torch.Tensor): Ground-truth values.

        Returns:
            torch.Tensor: euclidean distance loss.
        """
        if self.norm_fn is not None:
            y_pred = self.norm_fn(y_pred)
        loss = self.euclid_loss(y_pred, y_true)

        if self.reduction == "none":
            # single value per sequence
            return loss
        # reduction across seq., per batch
        elif self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            raise ValueError(
                f"{self.reduction} is not a proper value for the reduction argument. Use none, mean or sum."
            )


class _ElementwiseCSLoss(nn.Module):
    """
    Base of AdjustedMSELoss & AdjustedMAELoss: an elementwise error per CS, averaged per sequence (optionally only over
    the CSs w/ a non-zero value in prediction or label), then reduced across the sequences.

    Args:
        reduction (str): "none" (1 value per sequence), "mean" or "sum" across the sequences.
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax15" or
            None (no normalization, see the module docstring).
        scale_factor (float, optional): Factor by which to scale the prediction & label. The loss scales w/
            scale_factor^p (p = 2 for MSE, 1 for MAE); with Adam this has (almost) no effect on the training, as Adam
            normalizes the gradient magnitude - it only changes the loss values. Defaults to 1.
        masking (bool, optional): if True, the per-sequence mean only runs over the CSs w/ a non-zero value in the
            prediction or the label. Without effect for softmax (never exactly 0). Defaults to False.

    Author:
        Ayla Schröder
    """

    def __init__(self, reduction, normalization, scale_factor=1, masking=False):
        """Args: see the class docstring."""
        super().__init__()
        self.scale_factor = scale_factor
        self.masking = masking
        if masking and normalization == "softmax":
            warnings.warn("masking has no effect w/ softmax normalization: softmax outputs are never exactly 0")

        # normalization to have both tensors in probability space
        self.norm_fn = assign_normalization_fn(normalization)

        self.reduction = reduction
        _reduce(torch.zeros(1), reduction)  # validates the reduction

    def elementwise_error(self, y_pred, y_true):
        """error per CS, shape (N, C)"""
        raise NotImplementedError

    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred (torch.Tensor): Predicted values (logits, if normalization is not None).
            y_true (torch.Tensor): Ground-truth values.

        Returns:
            torch.Tensor: loss, reduced as defined by `reduction`
        """
        if self.norm_fn is not None:
            y_pred = self.norm_fn(y_pred)

        # scale first, then compute the error
        y_pred = y_pred * self.scale_factor
        y_true = y_true * self.scale_factor

        error = self.elementwise_error(y_pred, y_true)
        if self.masking:
            mask = (y_pred != 0) | (y_true != 0)  # False where both are zero (the error is 0 there anyway)
            loss_per_seq = error.sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
        else:
            loss_per_seq = error.mean(dim=-1)

        return _reduce(loss_per_seq, self.reduction)


class AdjustedMSELoss(_ElementwiseCSLoss):
    """
    Mean Squared Error (MSE) Loss per sequence (mean over the CSs; = Brier score / number of CSs), w/ optional upscaling
    & masking. Args: see _ElementwiseCSLoss.

    Author:
        Ayla Schröder
    """

    def elementwise_error(self, y_pred, y_true):
        """squared error per CS"""
        return (y_pred - y_true) ** 2


class AdjustedMAELoss(_ElementwiseCSLoss):
    """
    Mean Absolute Error (MAE) Loss per sequence (mean over the CSs; = total variation distance * 2 / number of CSs),
    w/ optional upscaling & masking. Args: see _ElementwiseCSLoss.

    Author:
        Ayla Schröder
    """

    def elementwise_error(self, y_pred, y_true):
        """absolute error per CS"""
        return (y_pred - y_true).abs()


class SoftCrossEntropyLoss(nn.Module):
    """
    Cross Entropy Loss for soft labels with customizable reduction, w/ softmax (gets the logits).
    = KL divergence KL(label || prediction) + entropy of the label: the same gradients as the KL divergence (which is
    therefore not a separate loss here). Like all Bregman-type losses, the minimizer of its expected value is the mean
    label.

    Args:
        reduction (str): Specifies the reduction to apply to the output:
            - "mean": Returns mean loss.
            - "sum": Returns summed loss.
            - "none": Returns element-wise loss.
    """

    def __init__(self, reduction):
        """Args: see the class docstring."""
        super().__init__()
        self.reduction = reduction

    def forward(self, y_pred, y_true):
        """Args:
            y_pred (torch.Tensor): logits, shape (N, C)
            y_true (torch.Tensor): target distributions, shape (N, C)

        Returns:
            torch.Tensor: loss, reduced as defined by `reduction`
        """
        # apply log_softmax to pred. before calc. cross entropy
        y_pred_log_softmax = F.log_softmax(y_pred, dim=1)
        loss = -(y_true * y_pred_log_softmax).sum(dim=1)

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()
        # else: "none" --> no reduction

        return loss


class CosineLoss(nn.Module):
    """
    Cosine similarity-based loss function. Converted to distance loss.

    Computes `1 - cosine_similarity`, which penalizes dissimilar vectors and
    encourages predictions and targets to align.

    Args:
        reduction (str): Specifies reduction to apply:
            - "mean": Returns mean loss.
            - "sum": Returns summed loss.
            - "none": Returns element-wise loss.
        normalization (str or None, optional): normalization of the predictions before the loss, "softmax",
            "entmax15" or None (no normalization: the predictions already are probability vectors, as inside
            RootCosineDistance; see the module docstring). Applied on raw logits, the cosine isn't even invariant to
            shifting all logits.
            Defaults to None.
        dim (int, optional): Dimension along which to compute cosine similarity.
            Defaults to 1.

    Authors:
        Ayla Schröder
    """

    def __init__(self, reduction, normalization=None, dim=1):
        """Args: see the class docstring."""
        super().__init__()
        self.norm_fn = assign_normalization_fn(normalization)
        self.cos = nn.CosineSimilarity(dim=dim)
        self.reduction = reduction

    def forward(self, pred, target):
        """
        Computes cosine similarity and converts to distance loss.

        Args:
            pred (torch.Tensor): Predicted vectors (logits, if normalization is not None).
            target (torch.Tensor): Target vectors.

        Returns:
            torch.Tensor: Scalar or tensor loss depending on `reduction`.
        """
        if self.norm_fn is not None:
            pred = self.norm_fn(pred)
        cos_sim = self.cos(
            pred, target
        )  # [-1, 1], close to 1 = similar dir., 0 = orthogonal, close to -1 = inverse dir.
        loss = 1.0 - cos_sim  # value range: [0, 2]lower when vectors are similar
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            # "none" --> no reduction
            return loss


class RootCosineDistance(nn.Module):
    """
    Cosine distance loss applied on root-transformed vectors.

    Raises predictions and targets to the given exponent before computing cosine
    distance loss. Useful when working with skewed distributions.

    With the default exponent 0.5 and both inputs being probability vectors (sum to 1), the
    root-transformed vectors have unit L2 norm, so the loss equals 1 - BC(p, q), with the
    Bhattacharyya coefficient BC = sum_i sqrt(p_i * q_i). This is the squared Hellinger distance
    H^2 (convention H^2 = 1 - BC, range [0, 1]). For other exponents
    it has no such interpretation.

    Args:
        reduction (str): 'mean', 'sum', or 'none'
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax15" or
            None (no normalization, see the module docstring).
        exponent (float, optional): Power to which predictions and targets are
            raised before comparison. Defaults to 0.5.

    Authors:
        Ayla Schröder
    """

    def __init__(self, reduction, normalization, exponent=0.5, eps=1e-8):
        """Args: see the class docstring."""
        super().__init__()
        self.reduction = reduction
        self.exponent = exponent
        self.eps = eps

        # normalization to have both tensors in probability space
        self.norm_fn = assign_normalization_fn(normalization)

        self.loss = CosineLoss(reduction=self.reduction)

    def forward(self, y_pred, y_true):
        """
        Computes root-transformed cosine distance loss.

        Args:
            y_pred (torch.Tensor): Predicted values.
            y_true (torch.Tensor): Ground-truth values.

        Returns:
            torch.Tensor: Scalar or tensor cosine distance loss.
        """
        if self.norm_fn is not None:
            y_pred = self.norm_fn(y_pred)

        y_pred = torch.clamp(y_pred, min=self.eps)

        y_pred = y_pred**self.exponent
        y_true = y_true**self.exponent
        return self.loss(y_pred, y_true)


class WassersteinLoss(nn.Module):
    """
    Earth Mover's Distance (EMD) (1-Wasserstein) loss for discrete 1D distributions.
    Captures order

    Args:
        reduction (str): 'mean', 'sum', or 'none'
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax15" or
            None (no normalization, see the module docstring).
        eps (float): numerical stability constant

    Author:
        Ayla Schröder
    """

    def __init__(self, reduction, normalization, eps=1e-8):
        """Args: see the class docstring."""
        super().__init__()

        # normalization to have both tensors in probability space
        self.norm_fn = assign_normalization_fn(normalization)

        assert reduction in ("mean", "sum", "none")
        self.reduction = reduction
        self.eps = eps

    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred (Tensor): logits, shape (N, C)
            y_true (Tensor): target distributions, shape (N, C)

        Returns:
            Wasserstein distance loss
        """

        # Convert logits to probabilities
        if self.norm_fn is not None:
            y_pred = self.norm_fn(y_pred)

        y_pred = torch.clamp(y_pred, min=self.eps)

        # Compute CDFs
        cdf_pred = torch.cumsum(y_pred, dim=1)
        cdf_true = torch.cumsum(y_true, dim=1)

        # Wasserstein distance
        loss = torch.sum(torch.abs(cdf_pred - cdf_true), dim=1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class JSDivergenceLoss(nn.Module):
    """
    Jensen-Shannon Divergence loss.

    Args:
        reduction (str): 'mean', 'sum', or 'none'
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax15" or
            None (no normalization, see the module docstring).
        eps (float): numerical stability constant

    Author:
        Ayla Schröder
    """

    def __init__(self, reduction, normalization, eps=1e-8):
        """Args: see the class docstring."""
        super().__init__()
        assert reduction in ("mean", "sum", "none")

        # normalization to have both tensors in probability space
        self.norm_fn = assign_normalization_fn(normalization)

        self.reduction = reduction
        self.eps = eps

    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred (Tensor): logits, shape (N, C)
            y_true (Tensor): target distributions, shape (N, C)

        Returns:
            JS divergence loss
        """

        if self.norm_fn is not None:
            y_pred = self.norm_fn(y_pred)

        p = torch.clamp(y_pred, min=self.eps)

        # Target distribution - needed for JS!
        q = torch.clamp(y_true, min=self.eps)

        # Mixture distribution
        m = 0.5 * (p + q)

        # KL(p || m)
        kl_pm = torch.sum(p * (torch.log(p) - torch.log(m)), dim=1)

        # KL(q || m)
        kl_qm = torch.sum(q * (torch.log(q) - torch.log(m)), dim=1)

        loss = 0.5 * (kl_pm + kl_qm)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class RPSLoss(nn.Module):
    """
    Ranked Probability Score (RPS) for discrete, ordered distributions (here: the CSs), unnormalized:
    sum_k (F_pred(k) - F_true(k))^2, F = cumulative distribution over the CSs.

    The discrete counterpart of the continuous ranked probability score (CRPS); for integer outcomes w/ unit spacing
    both are identical. With a one-hot label it is exactly the RPS; with a distributional label it is the squared
    Cramer distance, which differs from the expected RPS (label = probability of observing each CS) only by a term
    depending on the label alone.

    Author:
        Ayla Schröder
    """

    def __init__(self, reduction, normalization):
        """Args: see the class docstring."""
        super().__init__()

        # normalization to have both tensors in probability space
        self.norm_fn = assign_normalization_fn(normalization)

        assert reduction in ("mean", "sum", "none")
        self.reduction = reduction

    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred (Tensor): logits, shape (N, C)
            y_true (Tensor): target distributions, shape (N, C)

        Returns:
            RPS loss
        """

        if self.norm_fn is not None:
            y_pred = self.norm_fn(y_pred)

        # Compute CDFs
        cdf_pred = torch.cumsum(y_pred, dim=1)
        cdf_true = torch.cumsum(y_true, dim=1)

        # RPS per sample
        loss = torch.sum((cdf_pred - cdf_true) ** 2, dim=1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class WassersteinRootCosineLoss(nn.Module):
    """
    A composite loss combining Wasserstein Loss (EMD) and Root Cosine Distance (squared Hellinger distance).

    The final loss is computed as:
        loss = combi_factor * Wasserstein + (1 - combi_factor) * RootCosine
    Value ranges w/ C CSs: Wasserstein & RPS [0, C - 1], root cosine (squared Hellinger) [0, 1], JS divergence
    [0, ln 2] - combi_factor is not the effective weight of the 2 terms.
    Args:
        reduction (str): loss reduction.
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax15" or
            None (no normalization, see the module docstring).
        combi_factor (float, optional): Weight for Wasserstein loss.
            Must be in [0, 1]. Defaults to 0.5.
        exponent (float, optional): Exponent for Root Cosine Distance.
            Defaults to 0.5.
    Author:
        Ayla Schröder
    """

    def __init__(
        self,
        reduction,
        normalization,
        combi_factor=0.5,
        exponent=0.5,
    ):
        """Args: see the class docstring."""
        super().__init__()
        self.reduction = reduction
        self.combi_factor = combi_factor

        self.wasserstein_loss = WassersteinLoss(reduction=self.reduction, normalization=normalization)
        self.root_cosine_loss = RootCosineDistance(
            reduction=self.reduction, normalization=normalization, exponent=exponent
        )

    def forward(self, y_pred, y_true):
        """
        Computes the weighted Wasserstein + Root Cosine Distance loss.

        Args:
            y_pred (torch.Tensor): Predicted logits or probabilities.
            y_true (torch.Tensor): Ground-truth labels or distributions.
        Returns:
            torch.Tensor: Scalar composite loss.
        """
        loss_wass = self.wasserstein_loss(y_pred, y_true)
        loss_rcos = self.root_cosine_loss(y_pred, y_true)

        combi_loss = self.combi_factor * loss_wass + (1 - self.combi_factor) * loss_rcos

        return combi_loss


class RPS_RootCosineLoss(nn.Module):
    """
    A composite loss combining RPS and Root Cosine Distance (squared Hellinger distance).

    The final loss is computed as:
        loss = combi_factor * RPS + (1 - combi_factor) * RootCosine
    Value ranges w/ C CSs: Wasserstein & RPS [0, C - 1], root cosine (squared Hellinger) [0, 1], JS divergence
    [0, ln 2] - combi_factor is not the effective weight of the 2 terms.
    Args:
        reduction (str): loss reduction.
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax15" or
            None (no normalization, see the module docstring).
        combi_factor (float, optional): Weight for RPS loss.
            Must be in [0, 1]. Defaults to 0.5.
        exponent (float, optional): Exponent for Root Cosine Distance.
            Defaults to 0.5.
    Author:
        Ayla Schröder
    """

    def __init__(self, reduction, normalization, combi_factor=0.5, exponent=0.5):
        """Args: see the class docstring."""
        super().__init__()
        self.reduction = reduction
        self.combi_factor = combi_factor

        self.rps_loss = RPSLoss(reduction=self.reduction, normalization=normalization)
        self.root_cosine_loss = RootCosineDistance(
            reduction=self.reduction, normalization=normalization, exponent=exponent
        )

    def forward(self, y_pred, y_true):
        """
        Computes the weighted RPS + Root Cosine Distance loss.

        Args:
            y_pred (torch.Tensor): Predicted logits or probabilities.
            y_true (torch.Tensor): Ground-truth labels or distributions.
        Returns:
            torch.Tensor: Scalar composite loss.
        """
        loss_rps = self.rps_loss(y_pred, y_true)
        loss_rcos = self.root_cosine_loss(y_pred, y_true)

        combi_loss = self.combi_factor * loss_rps + (1 - self.combi_factor) * loss_rcos

        return combi_loss


class Wasserstein_JSDivergenceLoss(nn.Module):
    """
    A composite loss combining Wasserstein Loss (EMD) and Jensen-Shannon Divergence.

    The final loss is computed as:
        loss = combi_factor * Wasserstein + (1 - combi_factor) * JSDivergence
    Value ranges w/ C CSs: Wasserstein & RPS [0, C - 1], root cosine (squared Hellinger) [0, 1], JS divergence
    [0, ln 2] - combi_factor is not the effective weight of the 2 terms.
    Args:
        reduction (str): loss reduction.
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax15" or
            None (no normalization, see the module docstring).
        combi_factor (float, optional): Weight for Wasserstein loss.
            Must be in [0, 1]. Defaults to 0.5.
    Author:
        Ayla Schröder
    """

    def __init__(self, reduction, normalization, combi_factor=0.5):
        """Args: see the class docstring."""
        super().__init__()
        self.reduction = reduction
        self.combi_factor = combi_factor

        self.wasserstein_loss = WassersteinLoss(reduction=self.reduction, normalization=normalization)
        self.js_divergence_loss = JSDivergenceLoss(reduction=self.reduction, normalization=normalization)

    def forward(self, y_pred, y_true):
        """
        Computes the weighted Wasserstein + JSDivergence loss.

        Args:
            y_pred (torch.Tensor): Predicted logits or probabilities.
            y_true (torch.Tensor): Ground-truth labels or distributions.
        Returns:
            torch.Tensor: Scalar composite loss.
        """
        loss_wass = self.wasserstein_loss(y_pred, y_true)
        loss_jsd = self.js_divergence_loss(y_pred, y_true)

        combi_loss = self.combi_factor * loss_wass + (1 - self.combi_factor) * loss_jsd
        return combi_loss


def _tsallis15_entropy(p: torch.Tensor) -> torch.Tensor:
    """Tsallis entropy (alpha = 1.5) per row: (1 - sum_k p_k^1.5) / 0.75, as in entmax.losses.Entmax15LossFunction"""
    return (1 - (p * torch.sqrt(p)).sum(dim=-1)) / 0.75


class _Entmax15FenchelYoungFunction(torch.autograd.Function):
    """loss & gradient of Entmax15FenchelYoungLoss, per row"""

    @staticmethod
    def forward(ctx, logits, target):
        """logits (N, C), target probability vectors (N, C) -> loss (N,)"""
        p = entmax15(logits, dim=-1)
        loss = ((p - target) * logits).sum(dim=-1) + _tsallis15_entropy(p) - _tsallis15_entropy(target)
        ctx.save_for_backward(p - target)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        """d loss / d logits = entmax15(logits) - target"""
        (p_minus_target,) = ctx.saved_tensors
        return grad_output.unsqueeze(-1) * p_minus_target, None


class Entmax15FenchelYoungLoss(nn.Module):
    """
    Fenchel-Young loss of entmax15 (Blondel et al. 2020, Peters et al. 2019) for probability vectors as labels (soft
    targets): the entmax15 counterpart of the soft cross entropy for softmax.

        loss(z, q) = <p - q, z> + H(p) - H(q),   p = entmax15(z),   H = Tsallis entropy (alpha = 1.5)
        d loss / d z = p - q

    Gets the logits z.
    Non-negative, 0 if p = q. Unlike losses applied on the entmax15 probabilities (W1, RPS, MSE, ...),
    it also gives a gradient to CSs the model predicts as 0 & to one-hot predictions (see model/output_normalization.py)
    Like the soft cross entropy, the minimizer of its expected value is the mean label (Bregman-type loss). For one-hot
    labels identical to entmax.entmax15_loss. Only usable w/ the output normalization entmax15.

    Args:
        reduction (str): "none" (1 value per sequence), "mean" or "sum" across the sequences.

    Author:
        Ayla Schröder
    """

    def __init__(self, reduction):
        """Args: see the class docstring."""
        super().__init__()
        self.reduction = reduction
        _reduce(torch.zeros(1), reduction)  # validates the reduction

    def forward(self, y_pred, y_true):
        """
        Args:
            y_pred (torch.Tensor): logits, shape (N, C)
            y_true (torch.Tensor): target distributions, shape (N, C)

        Returns:
            torch.Tensor: loss, reduced as defined by `reduction`
        """
        return _reduce(_Entmax15FenchelYoungFunction.apply(y_pred, y_true), self.reduction)
