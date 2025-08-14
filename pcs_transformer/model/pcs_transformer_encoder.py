"""PyTorch precursor charge state (distribution) prediction model based on Transformer Encoder.

Can handle metadata inputs.

Author: Ayla Schröder
"""

from typing import Iterable

import torch
import torch.nn as nn

from ..layers.positional_encoding import PositionalEncoding

# from depthcharge.encoders import (
#     FloatEncoder,  # this is a sinusoidal encoding (also used by Casanovo)
# )


class PrecursorChargeStateTransformerEncoder(nn.Module):
    """Transformer Encoder model for precursor charge state (distribution) prediction.

    The model is based on the nn.TransformerEncoderLayer module from PyTorch.
    It can handle metadata inputs by integrating them before the Transformer Encoder layers.
    It can be used for different prediction tasks (relative, observed, dominant charge state (distribution)) by changing the final activation function.
    The model can also handle different metadata features by using a list of metadata feature names and their corresponding shapes.

    Author: Ayla Schröder
    """

    def __init__(
        self,
        max_seq_len: int,
        num_charges: int,
        alphabet: Iterable,
        embedding_output_dim: int = 64,
        num_heads: int = 16,
        ff_dim: int = 32,
        transformer_dropout: float = 0.1,
        num_transformer_layers: int = 6,
        model_flavour: str = "relative",
        scalar_meta_features_count: int = 0,
        categorical_meta_feat_nr_cat: Iterable = None,
        metadata_embedding_dim: int = 8,
        meta_integration_way: str = "pre_transf_concat",
    ):
        """Initialize the PrecursorChargeStateTransformerEncoder model.

        This model is based on the nn.TransformerEncoderLayer module from PyTorch.

        Args:
            max_seq_len (int): Maximum sequence length.
            num_charges (int): Number of charge states. Starting from charge state 1.
            alphabet (Iterable): Iterable of amino acids (alphabet).
            embedding_output_dim (int): Dimension of the output embedding. Defaults to 64.
            num_heads (int): Number of attention heads. Defaults to 16.
            ff_dim (int): Dimension of the feedforward network. Defaults to 32.
            transformer_dropout (float): Dropout rate for the Transformer layers. Defaults to 0.1.
            num_transformer_layers (int): Number of Transformer layers. Defaults to 6.
            model_flavour (str, optional): Model flavour for the final activation function. Defaults to "relative".
            model_features (Iterable, optional): List of metadata feature names. Defaults to None.
            scalar_meta_features_count (int, optional): number of scalar metadata features. Defaults to None.
            categorical_meta_feat_nr_cat (Iterable, optional): List of integers, indicating the number of categories for each categorical metadata feature. Defaults to None.
            metadata_embedding_dim (int, optional): Dimension of the metadata embedding. Defaults to 8.
            meta_integration_way (str, optional): way to integrate metadata, either by concatenating it to the end of the sequence along the embedding dimension or by multiplying it. Defaults to "pre_transf_concat". Alternative value is "pre_transf_mult".

        Raises:
            ValueError: If metadata_is_scalar is not provided when model_features is provided.
            ValueError: If neither scalar_meta_features_count nor categorical_meta_feat_nr_cat is provided when model_features is provided.
            ValueError: If meta_integration_way is not one of the predefined values ('pre_transf_mult', 'pre_transf_concat').

        Author: Ayla Schröder
        """

        super(PrecursorChargeStateTransformerEncoder, self).__init__()

        self.embedding_output_dim = embedding_output_dim
        self.max_seq_len = max_seq_len
        # tie the count of embeddings to the size of the vocabulary (count of amino acids)
        self.embeddings_count = len(alphabet)
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.transformer_dropout = transformer_dropout
        self.num_transformer_layers = num_transformer_layers
        self.num_charges = num_charges
        self.model_flavour = model_flavour

        self.total_metadata_features = scalar_meta_features_count

        if (scalar_meta_features_count > 0) or (
            categorical_meta_feat_nr_cat is not None
        ):
            self.total_metadata_features += (
                len(categorical_meta_feat_nr_cat)
                if categorical_meta_feat_nr_cat is not None
                else 0
            )
            self.scalar_meta_features_count = scalar_meta_features_count
            self.categorical_meta_feat_nr_cat = categorical_meta_feat_nr_cat
            self.metadata_embedding_dim = metadata_embedding_dim
            self.meta_integration_way = meta_integration_way
            if self.meta_integration_way not in [
                "pre_transf_mult",
                "pre_transf_concat",
            ]:
                raise ValueError(
                    f"the parameter meta_integration_way doesn't take the value '{meta_integration_way}'. Use 'pre_transf_mult' or 'pre_transf_concat'"
                )
            print(
                "# scalar metadata features:",
                self.scalar_meta_features_count,
                "\n# categories of categorical metadata features:",
                self.categorical_meta_feat_nr_cat,
                "\nmetadata embedding dim:",
                self.metadata_embedding_dim,
                "\nmeta_integration_way:",
                self.meta_integration_way,
            )
        print("--> total # of metadata features:", self.total_metadata_features)

        # embedding & positional encoding of sequence input
        self.encoder_embedding = nn.Embedding(
            num_embeddings=self.embeddings_count,
            embedding_dim=self.embedding_output_dim,
        )
        self.positional_encoding = PositionalEncoding(
            d_model=self.embedding_output_dim, max_seq_length=self.max_seq_len
        )

        # instantiate a list of TransformerEncoder layers
        self.encoder_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(  # using pre-defined module
                    d_model=self.embedding_output_dim,
                    nhead=self.num_heads,
                    dim_feedforward=self.ff_dim,
                    dropout=self.transformer_dropout,
                    activation="relu",  # can be a string (“relu” or “gelu”) or a unary callable https://pytorch.org/docs/stable/nn.functional.html#non-linear-activation-functions
                    # layer_norm_eps
                    batch_first=True,  # If True, then the input and output tensors are provided in the shape (batch, seq, feature). Default: False (seq, batch, feature).
                    # norm_first
                    # bias
                )
                for _ in range(self.num_transformer_layers)
            ]
        )

        # integrate metadata - differentiate scalar metadata features and categorical metadata features. Both are 1D, of shape (batch size).
        # scalar metadata features are in a range of [0, 1] and and will be passed to a fourier/sinusoidal encoding
        # categorical metadata features are k-hot encoded and will be passed through an nn.Embedding layer
        # in both cases the output shapes are (batch_size, metadata_embedding_dim)
        # all metadata features are concatenated, passed through a Linear layer, then a relu Activation, another linear layer and are then
        # unsqueezed to shape (batch_size, 1, metadata_embedding_dim) to fit the sequence embedding output for concatenation (along seq. dimension)
        if self.total_metadata_features > 0:
            if self.categorical_meta_feat_nr_cat is None:
                self.metadata_categorical_embedding_layers = None
            else:
                self.metadata_categorical_embedding_layers = nn.ModuleList(
                    [
                        nn.Embedding(
                            num_embeddings=categorical_meta_feat_nr_cat[i],
                            embedding_dim=self.metadata_embedding_dim,
                        )
                        for i in range(len(self.categorical_meta_feat_nr_cat))
                    ]
                )

            if self.scalar_meta_features_count <= 0:
                self.metadata_scalar_sinusoidal_encoding_layers = None
            else:
                self.metadata_scalar_sinusoidal_encoding_layers = nn.ModuleList(
                    [
                        # FloatEncoder(
                        #     d_model=self.metadata_embedding_dim,
                        #     # min_wavelength=,  # TODO find proper values
                        #     # max_wavelength=,
                        #     learnable_wavelengths=False,  # this is the default
                        # )
                        nn.Linear(
                            in_features=1,  # scalar metadata features are 1D tensors
                            out_features=self.metadata_embedding_dim,
                        )
                        for j in range(self.scalar_meta_features_count)
                    ]
                )

            self.combined_metadata_linear1 = nn.Linear(
                in_features=self.total_metadata_features * self.metadata_embedding_dim,
                out_features=self.metadata_embedding_dim,  # don't go to 64 right away
            )
            self.combined_metadata_activation = nn.ReLU()
            self.combined_metadata_linear2 = nn.Linear(
                in_features=self.metadata_embedding_dim,
                out_features=self.embedding_output_dim,
            )
            # TODO check if dropout helps here, Victor did it, Daniel not

        # Joels & Victors ideas & tests - without the optional part:
        # dense layer to bring the dimensions down to # of charge states, but still as a matrix of sequence length
        self.final_dense = nn.Linear(
            in_features=self.embedding_output_dim, out_features=self.num_charges
        )

        # activation - different options depending on prediction task
        if self.model_flavour == "relative":
            # regression problem
            self.final_activation = (
                nn.Identity()  # equivalent to tf "linear" == no activation
            )
            # sigmoid activation actually works better # TODO check
        elif self.model_flavour == "observed":
            # multi-label multi-class classification problem
            self.final_activation = nn.Sigmoid()  # focuses on on 0s & 1s
        elif self.model_flavour == "dominant":
            # multi-class clasmetadata_embedding_layerssification problem
            # input shape: (batch_size, seq_length, nr_of_charge_states) metadata_encoding
            # dim: A dimension along which Softmax will be computed (so every slice along dim will sum to 1).
            # --> dim=2 == charge dimension
            # self.final_activation = nn.Softmax(dim=2)   # resembles a probability distribution (sums to 1)

            # the torch loss function CrossEntropyLoss already contains LogSoftmax internally & expects raw logits --> don't apply Softmax here!
            self.final_activation = nn.Identity()  # == no activation
        else:
            raise ValueError(
                "you have to use one of the 3 predefined model flavours 'relative', 'observed' or 'dominant'"
            )

    def forward(
        self,
        src: torch.Tensor,
        list_of_scalar_meta_tensors: Iterable = None,
        list_of_categorical_meta_tensors: Iterable = None,
    ) -> torch.Tensor:
        """Forward pass of the model.

        Args:
            src (torch.Tensor): input sequence of shape (batch_size, seq_length)
            list_of_scalar_meta_tensors (Iterable, optional): list of scalar metadata tensors. Defaults to None (no scalar metadata available).
            list_of_categorical_meta_tensors (Iterable, optional): list of categorical metadata tensors. Defaults to None (no categorical metadata available).

        Returns:
            torch.Tensor (csd_prediction): charge state distribution prediction vector of shape (batch_size, nr_of_charge_states)

        Author: Ayla Schröder
        """
        # k-hot encoded sequence vectors, output shape: (batch_size, seq_length, embedding_output_dim)
        x = self.positional_encoding(self.encoder_embedding(src))

        # "early" metadata integration before transformer encoder
        if self.total_metadata_features > 0:
            # differentiate scalar & categorical metadata features, they have different embedding, results are in any case 2D: (batch_size, embedding_output_dim)
            if self.categorical_meta_feat_nr_cat is not None:
                print(
                    "# categorical layers:",
                    len(self.metadata_categorical_embedding_layers),
                    "their num_embeddings:",
                    [
                        x.num_embeddings
                        for x in self.metadata_categorical_embedding_layers
                    ],
                    "# entries in categorical data list:",
                    len(list_of_categorical_meta_tensors),
                    "w/ # unique values:",
                    [torch.unique(x) for x in list_of_categorical_meta_tensors],
                )

                # since every categorical feature has a specific number of categories, the ORDER MATTERS

                # for i, (cat_tensor, max_cat) in enumerate(zip(list_of_categorical_meta_tensors, self.categorical_meta_feat_nr_cat)):
                #     if (cat_tensor < 0).any() or (cat_tensor > max_cat).any():
                #         raise ValueError(f"Categorical metadata tensor at index {i} has out-of-range indices. Allowed: 0 to {max_cat}, but found min {cat_tensor.min().item()}, max {cat_tensor.max().item()}")

                # categorical_meta_embeddings = [
                #     meta_layer(metadata_vect)
                #     for meta_layer, metadata_vect in zip(
                #         self.metadata_categorical_embedding_layers,
                #         list_of_categorical_meta_tensors,
                #     )
                # ]
                categorical_meta_embeddings = []
                used_indices = set()

                for i, meta_layer in enumerate(
                    self.metadata_categorical_embedding_layers
                ):
                    expected_num_embeddings = (
                        meta_layer.num_embeddings
                    )  # this includes the +1 already
                    matched = False

                    for j, metadata_vect in enumerate(list_of_categorical_meta_tensors):
                        if j in used_indices:
                            continue  # already matched to a previous embedding

                        # Check if all indices in the tensor are within range
                        min_val = metadata_vect.min().item()
                        max_val = metadata_vect.max().item()

                        if 0 <= min_val and max_val < expected_num_embeddings:
                            # Match found
                            categorical_meta_embeddings.append(
                                meta_layer(metadata_vect)
                            )
                            used_indices.add(j)
                            matched = True
                            break  # move on to the next meta_layer

                    if not matched:
                        raise ValueError(
                            f"[ERROR] Could not find a matching metadata tensor for embedding layer {i} "
                            f"(expected indices < {expected_num_embeddings}).\n"
                            f"Check that `categorical_meta_feat_nr_cat` matches the actual metadata tensor order."
                        )

            else:
                categorical_meta_embeddings = []

            # print(
            #     "scalar layer", len(self.metadata_scalar_sinusoidal_encoding_layers),
            #     "scalar data", len(list_of_scalar_meta_tensors),
            #     [x.shape for x in list_of_scalar_meta_tensors]
            # )

            # for i, t in enumerate(list_of_scalar_meta_tensors):
            #     t_cpu = t.detach().cpu()
            #     if torch.isnan(t_cpu).any() or torch.isinf(t_cpu).any():
            #         print(f"[ERROR] Scalar metadata tensor {i} has NaNs or Infs!")
            #     else:
            #         print(f"[OK] Scalar metadata tensor {i}: shape={t_cpu.shape}, dtype={t_cpu.dtype}")

            # for i, t in enumerate(list_of_scalar_meta_tensors):
            #     print("Values:", t)
            #     if torch.isnan(t).any() or torch.isinf(t).any():
            #         print(f"Scalar meta tensor {i} contains NaN or Inf")

            #         raise ValueError("Bad scalar metadata tensor!")

            # for i, layer in enumerate(self.metadata_scalar_sinusoidal_encoding_layers):
            #     if torch.isnan(layer.weight).any() or torch.isinf(layer.weight).any():
            #         print(f"Layer {i} has bad weights!")

            # for i, (meta_layer, metadata_vect) in enumerate(zip(self.metadata_scalar_sinusoidal_encoding_layers, list_of_scalar_meta_tensors)):
            #     print(f"Layer {i} device: {meta_layer.weight.device}, Tensor {i} device: {metadata_vect.device}")

            if self.scalar_meta_features_count > 0:
                scalar_meta_embeddings = [
                    meta_layer(
                        metadata_vect.unsqueeze(1)
                    )  # needs a tensor of shape (batch_size, n_float)
                    for meta_layer, metadata_vect in zip(
                        self.metadata_scalar_sinusoidal_encoding_layers,
                        list_of_scalar_meta_tensors,
                    )
                ]
            else:
                scalar_meta_embeddings = []

            # combine both types of embedding in 1 list
            all_meta_embeddings = categorical_meta_embeddings + scalar_meta_embeddings
            # concatenate all the metadata features along the embedding dimension
            meta_concat = torch.cat(all_meta_embeddings, dim=-1)

            # pass concatenated metadata through a linear layer, activation and another linear layer --> (batchsize, embedding_size)
            # this lets the model learn how to use the metadata features & prevents overfitting
            meta_l1 = self.combined_metadata_linear1(meta_concat)
            meta_activation = self.combined_metadata_activation(meta_l1)
            meta_l2 = self.combined_metadata_linear2(meta_activation)
            # unsqueeze to make it 3D: (batch_size, 1, embedding_size)
            meta_3D = meta_l2.unsqueeze(1)

            # fusing using MULTIPLICATION --> (batch_size, sequence_length, embedding_size)
            if self.meta_integration_way == "pre_transf_mult":
                x = x * meta_3D
            # fusing using CONCATENATION --> (batch_size, sequence_length + n, embedding_size)
            if self.meta_integration_way == "pre_transf_concat":
                x = torch.cat((x, meta_3D), dim=1)

        # iterate over the list of TransformerEncoderLayers
        for enc_layer in self.encoder_layers:
            x = enc_layer(src=x)

        # bring embedding shape down to charge state vector size
        x = self.final_dense(x)
        # output of final_activation has shape: (batch_size, seq_length, nr_of_charge_states)
        x = self.final_activation(x)
        # calc. mean prediction per CS across sequence (dim=1) --> shape (batch_size, nr_of_charge_states)
        csd_prediction = torch.mean(
            x,
            dim=1,
        )

        return csd_prediction
