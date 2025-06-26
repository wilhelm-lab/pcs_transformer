"""methods to initialize & apply Pytorch loss functions & room for definition of custom losses

Author: Ayla Schröder
"""


import torch
import torch.nn as nn
from scipy.stats import norm  # to get z-score


def initialize_loss_criterion(
    loss_name: str, loss_reduction: str, model_flavour: str
) -> torch.nn.Module:
    """initialize loss criterion

    currently using pre-defined functions: https://pytorch.org/docs/stable/nn.html#loss-functions

    Args:
        loss_name (str): name of the loss function to be used
        loss_reduction (str): reduction method for the loss function
        model_flavour (str): flavour of the model (dominant, observed, relative)

    Returns:
        criterion (torch.nn.Module): initialized loss function

    Raises:
        NotImplementedError: if the loss function is not implemented
        ValueError: if the model flavour is not one of the predefined ones

    Author: Ayla Schröder
    """

    if loss_name is not None:
        if loss_name == "cross_entropy_loss":
            criterion = nn.CrossEntropyLoss(reduction=loss_reduction)

        elif loss_name == "binary_cross_entropy_loss":
            criterion = nn.BCELoss(reduction=loss_reduction)

        elif loss_name == "mean_squared_error_loss":
            criterion = nn.MSELoss(reduction=loss_reduction)

        elif loss_name == "mean_absolute_error_loss":
            criterion = nn.L1Loss(reduction=loss_reduction)

        elif loss_name == "cosine_embedding_loss":
            criterion = nn.CosineEmbeddingLoss(reduction=loss_reduction)

        elif loss_name == "euclidean_distance_loss":
            criterion = nn.PairwiseDistance(p=2)

        # TODO add custom loss functions

        else:
            raise NotImplementedError(
                f"{loss_name} is not available as loss. Choose from: cross_entropy_loss, binary_cross_entropy_loss, "
                "mean_squared_error_loss, mean_absolute_error_loss, cosine_embedding_loss, euclidean_distance_loss"
            )
    else:
        # the 3 default cases for the 3 model flavours
        if model_flavour == "dominant":
            criterion = nn.CrossEntropyLoss(reduction=loss_reduction)
        elif model_flavour == "observed":
            criterion = nn.BCELoss(reduction=loss_reduction)
        elif model_flavour == "relative":
            criterion = nn.MSELoss(reduction=loss_reduction)
        else:
            raise ValueError(
                f"you have to use one of the 3 predefined model flavours 'relative', 'observed' or 'dominant'"
            )

    return criterion


def calc_loss(
    prediction: torch.Tensor,
    label: torch.Tensor,
    criterion: torch.nn.Module,
    loss_mean_wo_1perc_worst: bool = False,
) -> torch.Tensor:
    """calculate loss

    The loss is calculated using the selected loss function. The loss function is applied to the prediction and label.

    Args:
        prediction (torch.Tensor): model prediction of shape (batch_size, nr_of_charge_states)
        label (torch.Tensor): true label
        criterion (torch.nn.Module): loss function
        loss_mean_wo_1perc_worst (bool): if True, the 1% worst predictions are ignored in the loss calculation.
            This requires the criterion being instantiated with reduction = "none". Defaults to False.

    Returns:
        loss (torch.Tensor): calculated loss

    Author: Ayla Schröder
    """

    if isinstance(criterion, nn.CosineEmbeddingLoss):
        # CosineEmbeddingLoss: loss = 1 - cos(x1, x2), if y=1 (y is annotated in 'target' variable)
        target = torch.ones(
            label.shape[0]
        )  # target needs to be of batch_size; train_label has shape (batch_size, nr_of_charge_states)
        loss = criterion(prediction, label, target)

    elif isinstance(criterion, nn.CrossEntropyLoss):
        # this is the dominant charge state case
        # CrossEntropyLoss expects only the index of the dominant class for the label, the prediction is the raw logits
        class_indices = torch.argmax(label, dim=1)
        loss = criterion(prediction, class_indices)

    else:
        loss = criterion(prediction, label)

    # TODO add custom loss functions

    # print("batch of losses before filtering", loss.shape)

    # filter losses to 99% CI if loss_mean_wo_1perc_worst is True
    if loss_mean_wo_1perc_worst:
        # # concept adopted from Chronologer paper (Deep learning from harmonized peptide libraries enables retention time prediction of diverse post translational modifications Damien Beau Wilburn,1,2,3 Ariana E. Shannon,1,2,3 Vic Spicer,4 Alicia L. Richards,5,6,7 Darien Yeung,4,8 Danielle L. Swaney,5,6,7 Oleg V. Krokhin,4 and Brian C. Searle)
        # # get a one-sided 99% confidence interval of loss distribution (assuming a normal distribution)
        # alpha = 0.01  # 1 - confidence_level
        # z_score_loss = norm.ppf(1 - alpha)  # 1-sided, e.g., 2.326 for 99%

        # mean_loss = torch.mean(loss)
        # std_loss = torch.std(loss, unbiased=True)  # unbiased=True uses n-1
        # n_loss = loss.numel()

        # # Margin of error
        # margin_loss = z_score_loss * (std_loss / sqrt(n_loss))

        # # one-sided Confidence interval - only upper bound (bad losses)
        # upper = mean_loss + margin_loss

        # only use better 99% quantile
        upper = torch.quantile(loss, 0.99)

        # remove stuff bigger/worse than 99% confidence interval & calc mean on filtered losses
        filtered_losses = loss[loss <= upper]
        # print(
        #     "99% quantile",
        #     upper.item(),
        #     # "std_loss",
        #     # std_loss.item(),
        #     # "n_loss",
        #     # n_loss,
        #     # "margin_loss",
        #     # margin_loss.item(),
        #     # "upper",
        #     # upper.item(),
        #     "\nafter filtering",
        #     filtered_losses.shape,
        # )

        return filtered_losses.mean()

    else:
        return loss
