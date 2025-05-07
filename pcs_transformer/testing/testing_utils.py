"""Pytorch model testing functionality

Author: Ayla Schröder
"""

from pathlib import Path
from typing import Iterable, Tuple

import pandas as pd
import torch

from ..training.loss_utils import calc_loss
from ..training.training_utils import metadata_vector_collector


def test_model_n_report(
    pcs_transformer_encoder: torch.nn.Module,
    hugg_dataset: object,
    device: torch.device,
    criterion: torch.nn.Module,
    seq_column: str,
    label_column: str,
    meta_feature_names: Iterable,
    meta_integration_way: str,
    model_name: str,
    outdir: Path,
) -> Tuple[Iterable, pd.DataFrame]:
    """Model inference on test set and reporting of results.

    Args:
        pcs_transformer_encoder (torch.nn.Module): Transformer model for protein charge state prediction.
        hugg_dataset (object): dlomix Charge Dataset object containing the test data.
        device (torch.device): CUDA device for model inference.
        criterion (torch.nn.Module): Loss function for model evaluation.
        seq_column (str): column name for the sequence information.
        label_column (str): column name for the label information.
        meta_feature_names (Iterable): list of metadata feature names.
        meta_integration_way (str): integration method for metadata features. Input to the model.
        model_name (str): name of the model.
        outdir (Path): output directory for saving the results.

    Returns:
        Iterable (collected_losses_list): list of loss values, one for each test sequence.
        pd.DataFrame (test_predictions_df): DataFrame containing the test predictions and losses per test sequence.

    Author: Ayla Schröder
    """

    pcs_transformer_encoder.eval()  # set the model to evaluation mode

    collected_test_losses = []
    test_predictions = []
    test_predictions_vector = []

    with torch.no_grad():  # No need to compute gradients during inference
        for batch in hugg_dataset.tensor_test_data:
            test_seq = batch[seq_column]
            test_label = batch[label_column]
            # prepare the data for the CUDA optimized model
            test_seq, test_label = test_seq.to(device, dtype=torch.long), test_label.to(
                device, dtype=torch.float32
            )

            # extract the metadata tensors from batch via names in metadata_col_list
            test_metadata_vectors, _ = metadata_vector_collector(
                batch, meta_feature_names, device
            )

            test_charge_prediction = pcs_transformer_encoder(
                src=test_seq,
                list_of_meta_tensors=test_metadata_vectors,
                meta_integration_way=meta_integration_way,
            )
            test_predictions_vector.append(test_charge_prediction)

            # loss - 1 value per sequence
            test_loss = calc_loss(test_charge_prediction, test_label, criterion)
            collected_test_losses.append(test_loss)

            # get & save the predicted dominant charge state
            if "dominant" in label_column:
                test_predictions.append(
                    test_charge_prediction.argmax(dim=1) + 1
                )  # for classification; +1 is needed, cause cs starts at 1, index is 0-based

    collected_losses_list = torch.cat(collected_test_losses).cpu().numpy()

    # save predictions & losses for test set
    # convert 1D tensor to numpy, then to df - first need to move to CPU: PyTorch tensors stored on a GPU (i.e., on CUDA) are not directly compatible with NumPy
    new_cols = {
        "predicted_vector": torch.cat(test_predictions_vector).cpu().numpy().tolist(),
        "loss": collected_losses_list.tolist(),
        # TODO check: if the order during batch creation is maintained - is the implicit matching done here correct?
        "label_cs_vector": hugg_dataset["test"][label_column],
        "label_dominant_cs": hugg_dataset["test"]["dominant_cs"],
        "modified_sequence": hugg_dataset["test"]["modified_sequence"],
        "PXD_ids": hugg_dataset["test"]["PXD_id"],
    }
    if "dominant" in label_column:
        new_cols["predicted_dom_cs"] = (
            torch.cat(test_predictions).cpu().numpy().tolist()
        )

    test_predictions_df = pd.DataFrame(new_cols)
    test_predictions_df.to_parquet(
        outdir / f"{model_name}_test_set_predictions_n_losses.parquet"
    )

    return collected_losses_list, test_predictions_df
