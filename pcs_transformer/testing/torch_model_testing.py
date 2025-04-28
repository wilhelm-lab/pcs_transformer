"""Pytorch model testing functionality

Author: Ayla Schröder
"""

import pandas as pd
import torch

from ..training.losses import calc_loss
from ..training.torch_model_training import metadata_vector_collector


def test_model_n_report(
    pcs_transformer_encoder,
    hugg_dataset,
    device,
    criterion,
    seq_column,
    label_column,
    meta_feature_names,
    meta_integration_way,
    model_name,
    outdir,
):
    # TODO add docstring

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
                    test_charge_prediction.argmax(dim=1)
                )  # for classification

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
