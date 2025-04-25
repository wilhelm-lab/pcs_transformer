"""Pytorch model training functionalities

Author: Ayla Schröder
"""

import torch
from torchinfo import summary
from torchview import draw_graph
from typing import Tuple


class EarlyStopper:
    # adjusted from https://stackoverflow.com/a/73704579

    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta

        self.epochs_wo_improvement = 0
        self.min_validation_loss = float('inf')
        self.best_model_state = None

    def early_stop(self, validation_loss, model):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.epochs_wo_improvement = 0
            self.best_model_state = model.state_dict()

        # val loss is increasing again (more than just fluctuation)
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.epochs_wo_improvement += 1
            if self.epochs_wo_improvement >= self.patience:
                return True
            
        return False


def metadata_vector_collector(
        batch: torch.Tensor, feature_name_list: list, device: torch.device
    ) -> Tuple[list, list]:
    # collects metadata vectors and determines the size of their second dimensions
    
    if feature_name_list is None:
        return None, None
    
    collected_metadata_vectors = []
    collected_metadata_sec_dim_shape = []

    for feature_name in feature_name_list:
        if feature_name in batch:
            # .to(device) needs to be done for each elem. in list
            collected_metadata_vectors.append(batch[feature_name].to(device))
            if batch[feature_name].dim() > 1:
                # 2D metadata with actual second dimension (e.g. one-hot-encoded categories)
                collected_metadata_sec_dim_shape.append(batch[feature_name].shape[1])
            else:
                # 1D metadata (e.g. scalar values) --> will need to add second dimension in model forward
                collected_metadata_sec_dim_shape.append(1)
        else:
            raise ValueError(f"Feature {feature_name} not found in batch")

    return collected_metadata_vectors, collected_metadata_sec_dim_shape


def model_summary_n_graph(model, tmp_input_data, OUTDIR):
    # tabular summary of the model architecture & parameters, etc.
    summary(
        model=model,
        input_data=tmp_input_data if len(tmp_input_data) < 2 else tmp_input_data[:-1],    
        col_names=[
            "input_size", "output_size", "num_params", "params_percent", 
            # "kernel_size", "mult_adds", "trainable"
        ],
        col_width=20,
        row_settings=["var_names"],
        depth=5,
    )

    # plot the model architecture
    # more settings possible, e.g. direction how graph is plotted (graph_dir param), 
    # check out https://github.com/mert-kurttutan/torchview?tab=readme-ov-file#documentation
    model_graph_c = draw_graph(
        model, 
        input_data=tmp_input_data, 
        save_graph=True,
        depth=1,   # only top level model layers, tensors & operations shown
        filename="model_architecture_condensed",
        directory=OUTDIR,
    )
    model_graph_c.visual_graph.render(format='svg')

    model_graph_w = draw_graph(
        model, 
        input_data=tmp_input_data, 
        save_graph=True,
        filename="model_architecture",
        directory=OUTDIR,
    )
    model_graph_w.visual_graph.render(format='svg')
    