"""custom loss functions for charge state distributions (CSD), all w/ the reductions "mean", "sum" & "none"

Author: Ayla Schröder
"""

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from entmax import entmax15  # , entmax_bisect


def assign_normalization_fn(normalization):
    """Assign normalization function based on the specified method.

    Args:
        normalization (str or None): Normalization method. Options are 'softmax', 'entmax', or None.

    Returns:
        function or None: Corresponding normalization function or None if no normalization is specified.

    Raises:
        ValueError: If an unknown normalization method is provided.
    """
    if normalization == "softmax":
        return partial(F.softmax, dim=-1)
    elif normalization == "entmax":
        return partial(entmax15, dim=-1)
    elif normalization is None:
        return None
    else:
        raise ValueError(f"Unknown normalization: {normalization}")


class EuclideanDistanceLoss(nn.Module):
    """
    Euclidean Distance Loss with customizable reduction.
    Args:
        reduction (str): Specifies the reduction to apply to the output:
            - "mean": Returns mean loss.
            - "sum": Returns summed loss.
            - "none": Returns element-wise loss.
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax" or
            None (predictions are already probability vectors), see assign_normalization_fn().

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


class AdjustedMSELoss(nn.Module):
    """
    Mean Squared Error (MSE) Loss with Upscaling applied beforehand.

    Args:
        reduction (str, optional): Specifies the reduction to apply to the output:
            - "mean": Returns mean loss.
            - "sum": Returns summed loss.
            - "none": Returns element-wise loss. Defaults to "mean".
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax" or
            None (predictions are already probability vectors), see assign_normalization_fn().
        scale_factor (float, optional): Factor by which to scale the prediction & label.
            Defaults to 1.
        masking (bool, optional): if True, reduces both tensors to those entries which have a non-zero value for
            at least one of the vectors. Defaults to False.

    Author:
        Ayla Schröder
    """

    def __init__(self, reduction, normalization, scale_factor=1, masking=False):
        """Args: see the class docstring."""
        super().__init__()
        self.scale_factor = scale_factor
        self.masking = masking

        # normalization to have both tensors in probability space
        self.norm_fn = assign_normalization_fn(normalization)

        self.reduction = reduction
        self.mse_loss = nn.MSELoss(reduction=self.reduction)

    def forward(self, y_pred, y_true):
        """
        Computes the upscaled MSE loss.

        Args:
            y_pred (torch.Tensor): Predicted values.
            y_true (torch.Tensor): Ground-truth values.

        Returns:
            torch.Tensor: Scaled MSE loss.
        """
        if self.norm_fn is not None:
            y_pred = self.norm_fn(y_pred)

        # scale first, then compute MSE
        y_pred = y_pred * self.scale_factor
        y_true = y_true * self.scale_factor

        loss = self.mse_loss(y_pred, y_true)

        if self.reduction == "mean":
            # can't apply masking
            return loss
        else:
            # MSE w/ reduction = "none" returns just the squared errors
            # --> need to calc. mean to get single value per seq.
            if not self.masking:
                loss_per_seq = loss.mean(dim=-1)

            # apply mask on the squared errors, before calc. the mean:
            else:
                zero_mask = (y_pred != 0) | (y_true != 0)  # False where both zero
                count_non_zero = zero_mask.sum(dim=1)
                loss_per_seq = loss.sum(dim=1) / (
                    count_non_zero + 1e-8  # to avoid division by zero in case prediction is totally off
                )

        return loss_per_seq


class AdjustedMAELoss(nn.Module):
    """
    Mean Absolute Error (MAE) Loss with Upscaling applied beforehand.

    Args:
        reduction (str, optional): Specifies the reduction to apply to the output:
            - "mean": Returns mean loss.
            - "sum": Returns summed loss.
            - "none": Returns element-wise loss. Defaults to "mean".
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax" or
            None (predictions are already probability vectors), see assign_normalization_fn().
        scale_factor (float, optional): Factor by which to scale the prediction & label.
            Defaults to 1.
        masking (bool, optional): if True, reduces both tensors to those entries which have a non-zero value for
            at least one of the vectors. Defaults to False.

    Author:
        Ayla Schröder
    """

    def __init__(self, reduction, normalization, scale_factor=1, masking=False):
        """Args: see the class docstring."""
        super().__init__()
        self.scale_factor = scale_factor
        self.masking = masking

        # normalization to have both tensors in probability space
        self.norm_fn = assign_normalization_fn(normalization)

        self.reduction = reduction
        self.mae_loss = nn.L1Loss(reduction=self.reduction)

    def forward(self, y_pred, y_true):
        """
        Computes the upscaled MAE loss.

        Args:
            y_pred (torch.Tensor): Predicted values.
            y_true (torch.Tensor): Ground-truth values.

        Returns:
            torch.Tensor: Scaled MAE loss.
        """
        if self.norm_fn is not None:
            y_pred = self.norm_fn(y_pred)

        # scale first, then compute MAE
        y_pred = y_pred * self.scale_factor
        y_true = y_true * self.scale_factor

        loss = self.mae_loss(y_pred, y_true)

        if self.reduction == "mean":
            # can't apply masking
            return loss
        else:
            # MAE w/ reduction = "none" returns just the absolute errors
            # --> need to calc. mean to get single value per seq.
            if not self.masking:
                loss_per_seq = loss.mean(dim=-1)

            # apply mask on the squared errors, before calc. the mean:
            else:
                # TODO need to add check that result is not empty
                zero_mask = (y_pred != 0) | (y_true != 0)  # False where both zero
                count_non_zero = zero_mask.sum(dim=1)
                loss_per_seq = loss.sum(dim=1) / (
                    count_non_zero + 1e-8  # to avoid division by zero in case prediction is totally off
                )

        return loss_per_seq


class SoftCrossEntropyLoss(nn.Module):
    """
    Cross Entropy Loss for soft labels with customizable reduction.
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


class AdjustedKLDivLoss(nn.Module):
    """
    Kullback-Leibler Divergence (KLDiv) Loss with customizable reduction.
    Args:
        reduction (str): Specifies the reduction to apply to the output:
            - "mean": Returns mean loss.
            - "sum": Returns summed loss.
            - "none": Returns element-wise loss.

    Author:
        Ayla Schröder
    """

    def __init__(self, reduction):
        """Args: see the class docstring."""
        super().__init__()
        self.reduction = reduction

        if self.reduction == "mean":
            self.kldiv_loss = nn.KLDivLoss(reduction="batchmean")
        else:
            self.kldiv_loss = nn.KLDivLoss(reduction=self.reduction)

    def forward(self, y_pred, y_true):
        """Args:
            y_pred (torch.Tensor): logits, shape (N, C)
            y_true (torch.Tensor): target distributions, shape (N, C)

        Returns:
            torch.Tensor: loss, reduced as defined by `reduction`
        """
        # apply log_softmax to predictions before passing to KLDivLoss - required to have probability distribution
        y_pred_log_softmax = F.log_softmax(y_pred, dim=1)
        loss_kl = self.kldiv_loss(y_pred_log_softmax, y_true)

        if self.reduction == "none":
            # KL output is 2D in case no reduction - need to reduce charge dimension
            loss_kl = loss_kl.mean(dim=-1)

        return loss_kl


class KLMSELoss(nn.Module):
    """
    A composite loss combining KL divergence and Mean Squared Error (MSE).

    The final loss is computed as:
        loss = scale_factor * (combi_factor * KL + (1 - combi_factor) * MSE)

    Args:
        reduction (str): loss reduction.
        combi_factor (float, optional): Weight for KL divergence loss.
            Must be in [0, 1]. Defaults to 0.5.
        scale_factor (float, optional): Scaling factor for the combined loss. Defaults to 1.

    Authors:
        Ayla Schröder
    """

    def __init__(self, reduction, combi_factor=0.2, scale_factor=1):
        """Args: see the class docstring."""
        super().__init__()
        self.reduction = reduction
        self.combi_factor = combi_factor
        self.scale_factor = scale_factor

        self.kldiv_loss = AdjustedKLDivLoss(reduction=self.reduction)
        self.mse_loss = AdjustedMSELoss(
            reduction=self.reduction,
            normalization="softmax",
            scale_factor=self.scale_factor,
            masking=False,
        )

    def forward(self, y_pred, y_true):
        """
        Computes the weighted KL + MSE loss.

        Args:
            y_pred (torch.Tensor): Predicted logits or probabilities.
            y_true (torch.Tensor): Ground-truth labels or distributions.

        Returns:
            torch.Tensor: Scalar composite loss.
        """
        loss_m = self.mse_loss(y_pred, y_true)  # softmax applied inside AdjustedMSELoss
        loss_kl = self.kldiv_loss(y_pred, y_true)

        # print("kl:", loss_kl.shape, loss_kl.dim())
        # print(loss_kl)
        # print("mse:", loss_m.shape, loss_m.dim())
        # print(loss_m)

        # combine the 2 losses, need to normalize (due to different value ranges)
        combi_loss = (
            self.combi_factor * loss_kl / loss_kl.detach().mean()
            + (1 - self.combi_factor) * loss_m / loss_m.detach().mean()
        )

        return combi_loss


class CosineLoss(nn.Module):
    """
    Cosine similarity-based loss function. Converted to distance loss.

    Computes `1 - cosine_similarity`, which penalizes dissimilar vectors and
    encourages predictions and targets to align.

    Args:
        reduction (str, optional): Specifies reduction to apply:
            - "mean": Returns mean loss.
            - "sum": Returns summed loss.
            - "none": Returns element-wise loss. Defaults to "mean".
        dim (int, optional): Dimension along which to compute cosine similarity.
            Defaults to 1.

    Authors:
        Ayla Schröder
    """

    def __init__(self, reduction, dim=1):
        """Args: see the class docstring."""
        super().__init__()
        self.cos = nn.CosineSimilarity(dim=dim)
        self.reduction = reduction

    def forward(self, pred, target):
        """
        Computes cosine similarity and converts to distance loss.

        Args:
            pred (torch.Tensor): Predicted vectors.
            target (torch.Tensor): Target vectors.

        Returns:
            torch.Tensor: Scalar or tensor loss depending on `reduction`.
        """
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
    H^2 (convention H^2 = 1 - BC, range [0, 1]). It is NOT the Hellinger distance itself
    (H = sqrt(1 - BC)) and NOT the Bhattacharyya distance (D_B = -ln BC). For other exponents
    it has no such interpretation.

    Args:
        reduction (str): 'mean', 'sum', or 'none'
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax" or
            None (predictions are already probability vectors), see assign_normalization_fn().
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


class KLRootCosineLoss(nn.Module):
    """
    A composite loss combining KL divergence and Root Cosine Distance.

    The final loss is computed as:
        loss = combi_factor * KL + (1 - combi_factor) * RootCosine

    Args:
        reduction (str): loss reduction.
        combi_factor (float, optional): Weight for KL divergence loss.
            Must be in [0, 1]. Defaults to 0.5.
        exponent (float, optional): Exponent for Root Cosine Distance.
            Defaults to 0.5.

    Authors:
        Ayla Schröder
    """

    def __init__(self, reduction, combi_factor=0.2, exponent=0.5):
        """Args: see the class docstring."""
        super().__init__()
        self.reduction = reduction
        self.combi_factor = combi_factor

        self.kldiv_loss = AdjustedKLDivLoss(reduction=self.reduction)
        self.root_cosine_loss = RootCosineDistance(reduction=self.reduction, normalization="softmax", exponent=exponent)

    def forward(self, y_pred, y_true):
        """
        Computes the weighted KL + Root Cosine Distance loss.

        Args:
            y_pred (torch.Tensor): Predicted logits or probabilities.
            y_true (torch.Tensor): Ground-truth labels or distributions.

        Returns:
            torch.Tensor: Scalar composite loss.
        """
        loss_kl = self.kldiv_loss(y_pred, y_true)
        loss_rcos = self.root_cosine_loss(y_pred, y_true)

        # print("kl:", loss_kl.shape, loss_kl.dim())
        # print(loss_kl)
        # print("rcos:", loss_rcos.shape, loss_rcos.dim())
        # print(loss_rcos)

        combi_loss = self.combi_factor * loss_kl + (1 - self.combi_factor) * loss_rcos

        return combi_loss


class WassersteinLoss(nn.Module):
    """
    Earth Mover's Distance (EMD) (1-Wasserstein) loss for discrete 1D distributions.
    Captures order

    Args:
        reduction (str): 'mean', 'sum', or 'none'
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax" or
            None (predictions are already probability vectors), see assign_normalization_fn().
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
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax" or
            None (predictions are already probability vectors), see assign_normalization_fn().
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
    Args:
        reduction (str): loss reduction.
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax" or
            None (predictions are already probability vectors), see assign_normalization_fn().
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
    Args:
        reduction (str): loss reduction.
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax" or
            None (predictions are already probability vectors), see assign_normalization_fn().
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
    Args:
        reduction (str): loss reduction.
        normalization (str or None): normalization of the predictions before the loss, "softmax", "entmax" or
            None (predictions are already probability vectors), see assign_normalization_fn().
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
