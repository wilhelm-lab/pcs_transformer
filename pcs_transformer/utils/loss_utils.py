"""methods to initialize & apply Pytorch loss functions

Author: Ayla Schröder
"""


import torch
import torch.nn as nn

from .custom_losses import (
    AdjustedMAELoss,
    AdjustedMSELoss,
    CosineLoss,
    EuclideanDistanceLoss,
    KLMSELoss,
    RootCosineSimilarity,
    pre_loss_norm,
)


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

        elif loss_name == "mse_loss":
            criterion = AdjustedMSELoss(
                reduction=loss_reduction, scale_factor=1, masking=False
            )

        elif loss_name == "mae_loss":
            criterion = AdjustedMAELoss(
                reduction=loss_reduction, scale_factor=1, masking=False
            )

        # elif loss_name == "cosine_embedding_loss":
        #     criterion = nn.CosineEmbeddingLoss(reduction=loss_reduction)

        elif loss_name == "euclidean_distance_loss":
            criterion = EuclideanDistanceLoss(reduction=loss_reduction)

        # 2 custom losses developed in MP25
        elif loss_name == "kl_mse_loss":
            # parameter values were optimized by Adrian, taken from "config_final_model.yaml": "KLMSELoss_02F100"
            criterion = KLMSELoss(
                reduction=loss_reduction, kl_alpha=0.2, scale_factor=100
            )

        elif loss_name == "root_cosine_similarity_loss":
            # info by Annette: "RootCosineSimilarity_05"
            criterion = RootCosineSimilarity(reduction=loss_reduction)

        # custom loss, analogous to Gorshkov et al. 2024
        elif loss_name == "cosine_similarity_loss":
            criterion = CosineLoss(reduction=loss_reduction)

        elif loss_name == "upscaled_mse_loss":
            criterion = AdjustedMSELoss(
                reduction=loss_reduction, scale_factor=100, masking=False
            )

        elif loss_name == "upscaled_mae_loss":
            criterion = AdjustedMAELoss(
                reduction=loss_reduction, scale_factor=100.0, masking=False
            )

        elif loss_name == "masked_mse_loss":
            criterion = AdjustedMSELoss(
                reduction=loss_reduction, scale_factor=1, masking=True
            )

        elif loss_name == "masked_mae_loss":
            criterion = AdjustedMAELoss(
                reduction=loss_reduction, scale_factor=1, masking=True
            )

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
    loss_percentile_excl_from_mean: float = None,
) -> torch.Tensor:
    """calculate loss

    The loss is calculated using the selected loss function. The loss function is applied to the prediction and label.

    Args:
        prediction (torch.Tensor): model prediction of shape (batch_size, nr_of_charge_states)
        label (torch.Tensor): true label
        criterion (torch.nn.Module): loss function
        loss_percentile_excl_from_mean (float): percentile of the worst predictions, which are to be ignored in the loss calculation.
            This requires the criterion being instantiated with reduction = "none". Defaults to None.

    Returns:
        loss (torch.Tensor): calculated loss

    Author: Ayla Schröder
    """
    # some special cases for certain loss functions
    if isinstance(criterion, nn.CrossEntropyLoss):
        # this is the dominant charge state case
        # CrossEntropyLoss expects only the index of the dominant class for the label, the prediction is the raw logits
        class_indices = torch.argmax(label, dim=1)
        loss = criterion(prediction, class_indices)

    # elif isinstance(criterion, nn.CosineEmbeddingLoss):
    #     # CosineEmbeddingLoss: loss = 1 - cos(x1, x2), if y=1 (y is annotated in 'target' variable)
    #     target = torch.ones(
    #         label.shape[0]
    #     )  # target needs to be of batch_size; train_label has shape (batch_size, nr_of_charge_states)
    #     # TODO pass device as argument
    #     target = target.to(device)
    #     loss = criterion(prediction, label, target)

    elif isinstance(criterion, KLMSELoss):
        # parameter values were optimized by Adrian, taken from "config_final_model.yaml":
        norm_pred_cs = pre_loss_norm(prediction, ntype="ntoz")
        loss = criterion(norm_pred_cs, label)

    elif isinstance(criterion, RootCosineSimilarity):
        # info by Annette: Für MAE ist RootCosine_05 die bessere Wahl
        norm_pred_cs = pre_loss_norm(prediction, ntype="softmax")
        loss = criterion(norm_pred_cs, label)

    # TODO add custom loss functions - if needed

    else:
        # all the other loss functions
        loss = criterion(prediction, label)

    print(loss.shape, loss.dim())
    print(loss)

    # filter distribution of seq-wise losses to exclude worst percentile (loss_percentile_excl_from_mean)
    if loss_percentile_excl_from_mean is not None:
        if criterion.reduction != "none":
            raise ValueError(
                "loss_percentile_excl_from_mean != None requires the loss criterion to be instantiated with reduction='none'."
            )
        upper = torch.quantile(loss, 1 - loss_percentile_excl_from_mean)

        # remove stuff bigger/worse than loss_percentile_excl_from_mean percentile & calc mean on filtered losses
        filtered_losses = loss[loss <= upper]
        return filtered_losses.mean()

    else:
        return loss
