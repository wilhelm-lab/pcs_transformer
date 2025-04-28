"""methods to initialize & apply Pytorch loss functions & room for definition of custom losses

Author: Ayla Schröder
"""

import torch
import torch.nn as nn


def initialize_loss_criterion(loss_name, loss_reduction, model_flavour):
    """https://pytorch.org/docs/stable/nn.html#loss-functions

    TODO docu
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


def calc_loss(prediction, label, criterion):
    # shape of prediction: (batch_size, nr_of_charge_states)
    # The loss is calculated using the selected loss function.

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

    return loss


# TODO add custom loss functions & their usage to above methods
