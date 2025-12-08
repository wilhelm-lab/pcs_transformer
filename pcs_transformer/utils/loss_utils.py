"""methods to initialize & apply Pytorch loss functions

Author: Ayla Schröder
"""


import torch
import torch.nn as nn

from .custom_losses import (
    AdjustedKLDivLoss,
    AdjustedMAELoss,
    AdjustedMSELoss,
    CosineLoss,
    EuclideanDistanceLoss,
    KLMSELoss,
    RootCosineSimilarity,
    pre_loss_norm,
)

available_losses = {
    "cross_entropy_loss": nn.CrossEntropyLoss,  # for dom. CS
    "binary_cross_entropy_loss": nn.BCELoss,  # for obs. CSs, TODO not yet tried
    "mse_loss": AdjustedMSELoss,
    "mae_loss": AdjustedMAELoss,
    # "cosine_embedding_loss": nn.CosineEmbeddingLoss,
    "euclidean_distance_loss": EuclideanDistanceLoss,
    "kl_div_loss": AdjustedKLDivLoss,
    "kl_mse_loss": KLMSELoss,
    "root_cosine_similarity_loss": RootCosineSimilarity,
    "cosine_similarity_loss": CosineLoss,  # custom loss, analogous to Gorshkov et al. 2024
    # TODO add more custom losses here
}


def initialize_loss_criterion(
    loss_name: str, loss_params: str, model_flavour: str
) -> torch.nn.Module:
    """initialize loss criterion

    currently using pre-defined functions: https://pytorch.org/docs/stable/nn.html#loss-functions

    Args:
        loss_name (str): name of the loss function to be used
        loss_params (dict): parameters for the loss function
        model_flavour (str): flavour of the model (dominant, observed, relative)

    Returns:
        criterion (torch.nn.Module): initialized loss function

    Raises:
        NotImplementedError: if the loss function is not implemented
        ValueError: if the model flavour is not one of the predefined ones

    Author: Ayla Schröder
    """

    if loss_name not in available_losses.keys() and loss_name is not None:
        raise NotImplementedError(
            f"{loss_name} is not available as loss. Choose from: {', '.join(available_losses.keys().to_list())}"
        )

    default_loss = available_losses["cross_entropy_loss"]  # for dominant CS
    if model_flavour == "observed":
        default_loss = available_losses["binary_cross_entropy_loss"]
    elif model_flavour == "relative":
        default_loss = available_losses["mse_loss"]

    loss_class = available_losses.get(loss_name, default_loss)
    criterion = loss_class(**loss_params)
    print(f"Chosen loss: {loss_class.__name__}")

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

    # TODO remove again
    # print(loss.shape, loss.dim())
    # print(loss)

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
