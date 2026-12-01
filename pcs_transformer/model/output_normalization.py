"""Output normalization of the model: logits -> probability vector over the CSs.

The model always returns logits. How they are turned into a probability vector is ONE setting of the model
(config: model > output_normalization), read by everything that needs probabilities: the loss (see
loss_utils.initialize_loss_criterion), the CSD evaluation metrics during validation, inference & calibration. So a model
is trained, validated & applied with the same normalization.

    softmax   dense: every CS gets some mass (tails)
    entmax15  sparse: exact zeros possible (Peters et al. 2019, alpha = 1.5)

Note on entmax15: its Jacobian is zero for every CS outside the support (predicted 0), and a one-hot output (largest
logit >= 2 above the 2nd) has an all-zero Jacobian. Losses applied on the entmax15 probabilities (W1, RPS, MSE, ...)
therefore give NO gradient to a CS predicted as 0, not even if the label has mass there, and none at all to a one-hot
prediction. The Fenchel-Young loss of entmax15 (custom_losses.Entmax15FenchelYoungLoss, gradient p - q w.r.t. the
logits) doesn't have this problem - like cross entropy for softmax.

Author: Ayla Schröder
"""

from functools import partial
from typing import Callable

import torch
import torch.nn.functional as F
from entmax import entmax15

OUTPUT_NORMALIZATIONS = {
    "softmax": partial(F.softmax, dim=-1),
    "entmax15": partial(entmax15, dim=-1),
}
DEFAULT_CSD_OUTPUT_NORMALIZATION = "entmax15"
# older configs (loss_params > normalization) used "entmax" for entmax15
_ALIASES = {"entmax": "entmax15"}


def canonical_output_normalization(name: str | None) -> str | None:
    """the canonical name of an output normalization ("entmax" -> "entmax15"); None & "None" -> None

    Raises:
        ValueError: unknown normalization
    """
    if name in (None, "None"):
        return None
    name = _ALIASES.get(name, name)
    if name not in OUTPUT_NORMALIZATIONS:
        raise ValueError(f"Unknown output normalization {name!r}, choose from {list(OUTPUT_NORMALIZATIONS)}")
    return name


def output_normalization_fn(name: str | None) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """the function logits -> probabilities (along the last dim); None: no normalization"""
    name = canonical_output_normalization(name)
    return None if name is None else OUTPUT_NORMALIZATIONS[name]
