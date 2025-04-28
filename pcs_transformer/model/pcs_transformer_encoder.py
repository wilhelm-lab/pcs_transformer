"""PyTorch precursor charge state (distribution) prediction model based on Transformer Encoder.

Can handle metadata inputs.

Author: Ayla Schröder
"""

import torch
import torch.nn as nn

from ..layers.positional_encoding import PositionalEncoding


class PrecursorChargeStateTransformerEncoder(nn.Module):
    """_summary_

    Args:
        nn (_type_): _description_

    Returns:
        csd_prediction (): shape (batch_size, nr_of_charge_states)
    """

    def __init__(
        self,
        embedding_output_dim,
        max_seq_len,
        alphabet,
        num_heads,
        ff_dim,
        transformer_dropout,
        num_transformer_layers,
        num_charges,
        model_flavour="relative",
        model_features=None,  # these are the metadata features
        metadata_sec_dim_shapes=None,
    ):
        super(PrecursorChargeStateTransformerEncoder, self).__init__()

        # tie the count of embeddings to the size of the vocabulary (count of amino acids)
        self.embedding_output_dim = embedding_output_dim
        self.max_seq_len = max_seq_len
        self.embeddings_count = len(alphabet)
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.transformer_dropout = transformer_dropout
        self.num_transformer_layers = num_transformer_layers
        self.num_charges = num_charges
        self.model_flavour = model_flavour
        self.metadata_feature_names = model_features
        if self.metadata_feature_names:
            self.number_of_metadata_cols = len(self.metadata_feature_names)
        self.metadata_sec_dim_shapes = metadata_sec_dim_shapes

        # embedding & positional encoding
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

        # integrate metadata
        self.metadata_embedding_layers = None
        self.combined_metadata_embedding = None

        if self.metadata_feature_names:
            if not self.metadata_sec_dim_shapes:
                raise ValueError(
                    "metadata_feature_dimensions must be provided if model_features (==metadata_feature_names) are provided"
                )
            # each metadata feature gets a Dense layer for encoding (required for those features that are not numerical)
            # --> do it for all, cause can't differentiate at that point
            # it DOES NOT work to initialize the linear layer just with in_features=1. this value MUST be the actual dimension, that will be transfomed to out_features :/
            # --> so we can't use the same layer definition for all metadata features (the 1D, which could be un-squeezed to 2D and the already initially 2D ones),
            # instead we need to differentiate by current shape
            self.metadata_embedding_layers = nn.ModuleList(
                [
                    nn.Linear(
                        in_features=dim_shape, out_features=self.embedding_output_dim
                    )
                    for dim_shape in self.metadata_sec_dim_shapes
                ]
            )
            # after concatenation along embedding dimension (done in forward), pass through a linear layer
            self.combined_metadata_embedding = nn.Linear(
                in_features=self.embedding_output_dim
                * len(self.metadata_sec_dim_shapes),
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
        self, src, list_of_meta_tensors=None, meta_integration_way="pre_transf_mult"
    ):
        # just hand over list_of_meta_tensors=None if no metadata is available

        # k-hot encoded vectors, output shape: [32, 30, 64] (batch_size, seq_length, embedding_output_dim)
        x = self.positional_encoding(self.encoder_embedding(src))

        # "early" metadata integration before transformer encoder
        if self.metadata_feature_names:
            # embed each metadata feature in a Dense layer --> (batchsize, embedding dim)
            # differentiate between 1D & 2D metadata features (1D needs unsqueeze to broadcast metadata_vect to the embedding dimension (make it 2D))
            metadata_embeddings = [
                meta_layer(metadata_vect)
                if metadata_vect.dim() == 2
                else meta_layer(metadata_vect.unsqueeze(1))
                for meta_layer, metadata_vect in zip(
                    self.metadata_embedding_layers, list_of_meta_tensors
                )
            ]
            # concatenate the metadata layers along embedding dimension
            concat_metadata = torch.cat(metadata_embeddings, dim=-1)
            # pass the concatenated metadata layers through a Dense layer --> (batchsize, embedding dim)
            # & unsqueeze to broadcast metadata_encoding to the sequence dimension (the middle dimension!, make it 3D)
            shared_metadata_embedding_3D = self.combined_metadata_embedding(
                concat_metadata
            ).unsqueeze(1)

            # fusing using MULTIPLICATION --> (batch_size, sequence_length, embedding_size)
            if meta_integration_way == "pre_transf_mult":
                x = x * shared_metadata_embedding_3D
            # fusing using CONCATENATION --> (batch_size, sequence_length + n, embedding_size)
            elif meta_integration_way == "pre_transf_concat":
                x = torch.cat((x, shared_metadata_embedding_3D), dim=1)
            else:
                raise IOError(
                    f"the parameter meta_integration_way doesn't take the value '{meta_integration_way}'. Use 'pre_transf_mult' or 'pre_transf_concat'"
                )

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
