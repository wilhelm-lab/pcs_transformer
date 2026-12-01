"""PyTorch precursor charge state (distribution) prediction model based on Transformer Encoder.

Can handle metadata inputs.

Author: Ayla Schröder
"""

from typing import Iterable

import torch
import torch.nn as nn

from ..layers.positional_encoding import PositionalEncoding
from ..output_normalization import (
    DEFAULT_CSD_OUTPUT_NORMALIZATION,
    canonical_output_normalization,
    output_normalization_fn,
)


def _encoded_seq_len(max_seq_len: int) -> int:
    """Width of an encoded sequence: max_seq_len residues + the 2 terminus tokens, as defined by dlomix."""
    try:
        from dlomix.data.processing import padded_sequence_length
    except ImportError as err:
        raise ImportError("this model needs dlomix >= 0.3 (max_seq_len = residues, excl. terminus tokens).") from err
    return padded_sequence_length(max_seq_len, with_termini=True)


class PrecursorChargeStateTransformerEncoder(nn.Module):
    """Transformer Encoder model for precursor charge state (distribution) prediction.

    The model is based on the nn.TransformerEncoderLayer module from PyTorch.
    It can handle metadata inputs by integrating them before the Transformer Encoder layers.
    It can be used for different prediction tasks (relative, observed, dominant charge state (distribution)) by changing
    the final activation function.
    forward() returns logits (relative & dominant); to_probabilities() turns them into probability vectors w/ the output
    normalization of the model (relative: output_normalization, softmax or entmax15; dominant: softmax) - the one
    setting used by the loss, validation, inference & calibration.
    Metadata: categorical features (integer categories -> nn.Embedding) & scalar features (-> nn.Linear) are combined
    into 1 metadata token that is appended to the sequence (pre_transf_concat) or multiplied w/ it (pre_transf_mult).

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
        categorical_meta_embedding_init_std: Iterable | None = None,
        output_normalization: str | None = None,
    ):
        """Initialize the PrecursorChargeStateTransformerEncoder model.

        This model is based on the nn.TransformerEncoderLayer module from PyTorch.

        Args:
            max_seq_len (int): Maximum peptide length in residues, excl. the 2 terminus tokens
                (dlomix >= 0.3 convention).
            num_charges (int): Number of charge states. Starting from charge state 1.
            alphabet (Iterable): Iterable of amino acids (alphabet).
            embedding_output_dim (int): Dimension of the output embedding. Defaults to 64.
            num_heads (int): Number of attention heads. Defaults to 16.
            ff_dim (int): Dimension of the feedforward network. Defaults to 32.
            transformer_dropout (float): Dropout rate for the Transformer layers. Defaults to 0.1.
            num_transformer_layers (int): Number of Transformer layers. Defaults to 6.
            model_flavour (str, optional): Model flavour for the final activation function. Defaults to "relative".
            scalar_meta_features_count (int, optional): number of scalar metadata features. Defaults to 0.
            categorical_meta_feat_nr_cat (Iterable, optional): List of integers, indicating the number of categories
                for each categorical metadata feature. Defaults to None.
            metadata_embedding_dim (int, optional): Dimension of the metadata embedding. Defaults to 8.
            meta_integration_way (str, optional): way to integrate metadata, either by concatenating it to the end of
                the sequence along the embedding dimension or by multiplying it. Defaults to "pre_transf_concat".
                Alternative value is "pre_transf_mult".
            categorical_meta_embedding_init_std (Iterable, optional): per categorical metadata feature (same order as
                categorical_meta_feat_nr_cat) the std of the normal distribution its embedding is initialized with;
                0 initializes it w/ zeros (= no deviation at the start), None keeps the nn.Embedding default N(0, 1).
                Only relevant for training, loaded weights replace the initialization. Defaults to None (all N(0, 1)).
            output_normalization (str, optional): logits -> probabilities, see to_probabilities() &
                output_normalization.py. relative: "entmax15" or "softmax" (None: entmax15); dominant: only "softmax"
                (None: softmax); observed: None (the sigmoid is already the final activation). Defaults to None.

        Raises:
            ValueError: If meta_integration_way is not one of the predefined values
                ('pre_transf_mult', 'pre_transf_concat') in case of presence of metadata.
            ValueError: If categorical_meta_embedding_init_std doesn't have 1 entry per categorical feature.
            ValueError: If model_flavour is not one of 'relative', 'observed' or 'dominant'.
            ValueError: If output_normalization doesn't fit the model flavour.

        Author: Ayla Schröder
        """

        super().__init__()

        self.embedding_output_dim = embedding_output_dim
        self.max_seq_len = max_seq_len
        # tie the count of embeddings to the size of the vocabulary
        # token IDs aren't continuous (--> not len(alphabet)); ID 0 is the padding token,
        # unless the alphabet defines "-"
        self.embeddings_count = max(alphabet.values()) + 1
        self.padding_token = alphabet.get("-", 0)
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.transformer_dropout = transformer_dropout
        self.num_transformer_layers = num_transformer_layers
        self.num_charges = num_charges
        self.model_flavour = model_flavour

        self.total_metadata_features = scalar_meta_features_count

        if (scalar_meta_features_count > 0) or (categorical_meta_feat_nr_cat is not None):
            self.total_metadata_features += (
                len(categorical_meta_feat_nr_cat) if categorical_meta_feat_nr_cat is not None else 0
            )
            self.scalar_meta_features_count = scalar_meta_features_count
            self.categorical_meta_feat_nr_cat = categorical_meta_feat_nr_cat
            self.metadata_embedding_dim = metadata_embedding_dim
            self.meta_integration_way = meta_integration_way
            if self.meta_integration_way not in [
                "pre_transf_mult",
                "pre_transf_concat",
                None,
            ]:
                raise ValueError(
                    f"""the parameter meta_integration_way doesn't take the value '{meta_integration_way}'.
                    When metatada is provided, use 'pre_transf_mult' or 'pre_transf_concat'. Else None"""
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
            d_model=self.embedding_output_dim,
            max_seq_length=_encoded_seq_len(self.max_seq_len),
        )

        # instantiate a list of TransformerEncoder layers
        # activation can be a string (“relu” or “gelu”) or a unary callable
        # https://pytorch.org/docs/stable/nn.functional.html#non-linear-activation-functions
        self.encoder_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(  # using pre-defined module
                    d_model=self.embedding_output_dim,
                    nhead=self.num_heads,
                    dim_feedforward=self.ff_dim,
                    dropout=self.transformer_dropout,
                    activation="relu",
                    # layer_norm_eps
                    batch_first=True,  # If True, input & output tensors are (batch, seq, feature)
                    # norm_first
                    # bias
                )
                for _ in range(self.num_transformer_layers)
            ]
        )

        # integrate metadata - differentiate scalar metadata features and categorical metadata features.
        # Both are 1D, of shape (batch size).
        # scalar metadata features (scaled to [0, 1]) are passed through an nn.Linear layer each
        # categorical metadata features (integer categories) are passed through an nn.Embedding layer each
        # in both cases the output shapes are (batch_size, metadata_embedding_dim)
        # all metadata features are concatenated, passed through a Linear layer, then a relu Activation,
        # another linear layer and are then unsqueezed to shape (batch_size, 1, metadata_embedding_dim) to fit the
        # sequence embedding output for concatenation (along seq. dimension)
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
                if categorical_meta_embedding_init_std is not None:
                    if len(categorical_meta_embedding_init_std) != len(self.categorical_meta_feat_nr_cat):
                        raise ValueError(
                            "categorical_meta_embedding_init_std needs 1 entry per categorical metadata feature"
                        )
                    for layer, std in zip(
                        self.metadata_categorical_embedding_layers, categorical_meta_embedding_init_std
                    ):
                        if std is not None:
                            nn.init.normal_(layer.weight, mean=0.0, std=std)

            if self.scalar_meta_features_count <= 0:
                self.metadata_scalar_encoding_layers = None
            else:
                self.metadata_scalar_encoding_layers = nn.ModuleList(
                    [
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

        # dense layer to bring the dimensions down to # of charge states, but still as a matrix of sequence length
        self.final_dense = nn.Linear(in_features=self.embedding_output_dim, out_features=self.num_charges)

        # activation - different options depending on prediction task
        if self.model_flavour == "relative":
            # regression problem
            self.final_activation = (
                nn.Identity()  # == no activation
            )
        elif self.model_flavour == "observed":
            # multi-label classification problem
            self.final_activation = nn.Sigmoid()  # focuses on on 0s & 1s
        elif self.model_flavour == "dominant":
            # multi-class classification problem
            # the torch loss function CrossEntropyLoss already contains LogSoftmax internally & expects raw logits
            # --> don't apply Softmax here!
            self.final_activation = nn.Identity()  # == no activation
        else:
            raise ValueError(
                "you have to use one of the 3 predefined model flavours 'relative', 'observed' or 'dominant'"
            )

        # logits -> probabilities (to_probabilities), shared by loss, validation, inference & calibration
        output_normalization = canonical_output_normalization(output_normalization)
        if self.model_flavour == "relative":
            self.output_normalization = output_normalization or DEFAULT_CSD_OUTPUT_NORMALIZATION
        elif self.model_flavour == "dominant":
            if output_normalization not in (None, "softmax"):
                raise ValueError(f"dominant CS models use softmax (cross entropy), not {output_normalization!r}")
            self.output_normalization = "softmax"
        else:
            if output_normalization is not None:
                raise ValueError("observed CS models have a sigmoid output, output_normalization must be None")
            self.output_normalization = None
        self._normalization_fn = output_normalization_fn(self.output_normalization)

    def to_probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """Model output (logits, as returned by forward()) -> probability vectors w/ the output normalization of the
        model (identity for the observed flavour, its output is already a sigmoid).

        Args:
            logits (torch.Tensor): shape (batch_size, nr_of_charge_states)

        Returns:
            torch.Tensor: same shape, every row sums to 1 (relative & dominant)

        Author: Ayla Schröder
        """
        return logits if self._normalization_fn is None else self._normalization_fn(logits)

    def forward(
        self,
        src: torch.Tensor,
        list_of_scalar_meta_tensors: Iterable | None = None,
        list_of_categorical_meta_tensors: Iterable | None = None,
        provided_cat_meta_embedding: dict | None = None,
        provided_dense_metadata: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass of the model.

        Args:
            src (torch.Tensor): input sequence of shape (batch_size, seq_length)
            list_of_scalar_meta_tensors (Iterable, optional): list of scalar metadata tensors. Defaults to None
                (no scalar metadata available).
            list_of_categorical_meta_tensors (Iterable, optional): list of categorical metadata tensors.
                Defaults to None (no categorical metadata available).
            provided_cat_meta_embedding (dict, optional): instead of the categorical metadata values, a dict with the
                following schema can be provided:
                {position of this metadata in list_of_categorical_meta_tensors : torch.Tensor with the metadata
                    embeddings of shape (batch_size, meta_embedding_dim)}
            provided_dense_metadata (torch.Tensor, optional): the fused metadata representation (input of the
                metadata activation, shape (batch_size, meta_embedding_dim)), bypassing all metadata embeddings.
                Defaults to None.

        Returns:
            torch.Tensor: shape (batch_size, nr_of_charge_states), 1 row per sequence, 1 value per CS (the mean over
                the non-padding positions of the sequence). What the values are depends on the model flavour:
                - relative (CSD) & dominant: logits, i.e. unnormalized scores (any real number, the rows don't sum
                  to 1). to_probabilities() turns them into probability vectors w/ the output normalization of the
                  model (relative: output_normalization, softmax or entmax15; dominant: softmax). The losses get these
                  logits & normalize them themselves.
                - observed: a probability per CS (sigmoid, each in [0, 1]; the rows don't sum to 1).

        Author: Ayla Schröder
        """
        # k-hot encoded sequence vectors, output shape: (batch_size, seq_length, embedding_output_dim)
        x = self.positional_encoding(self.encoder_embedding(src))
        # True at padding positions: ignored by the attention & the final mean
        padding_mask = src == self.padding_token

        # "early" metadata integration before transformer encoder
        if provided_dense_metadata is not None:
            # gradient descent / calibration directly on the fused metadata representation
            # (the input to combined_metadata_activation), bypassing the categorical/scalar embeddings
            meta_l1 = provided_dense_metadata
        elif self.total_metadata_features > 0:
            # differentiate scalar & categorical metadata features, they have different embedding,
            # results are in any case 2D: (batch_size, embedding_output_dim)
            if self.categorical_meta_feat_nr_cat is not None:
                # since every categorical feature has a specific number of categories, the ORDER MATTERS
                categorical_meta_embeddings = []
                for idx, (meta_layer, metadata_vect) in enumerate(
                    zip(
                        self.metadata_categorical_embedding_layers,
                        list_of_categorical_meta_tensors,
                    )
                ):
                    if (provided_cat_meta_embedding is not None) and (idx in provided_cat_meta_embedding.keys()):
                        categorical_meta_embeddings.append(provided_cat_meta_embedding[idx])
                    else:
                        categorical_meta_embeddings.append(meta_layer(metadata_vect))

            else:
                categorical_meta_embeddings = []

            if self.scalar_meta_features_count > 0:
                scalar_meta_embeddings = [
                    meta_layer(metadata_vect.unsqueeze(1))  # needs a tensor of shape (batch_size, n_float)
                    for meta_layer, metadata_vect in zip(
                        self.metadata_scalar_encoding_layers,
                        list_of_scalar_meta_tensors,
                    )
                ]
            else:
                scalar_meta_embeddings = []

            # combine both types of embedding in 1 list
            all_meta_embeddings = categorical_meta_embeddings + scalar_meta_embeddings
            # concatenate all the metadata features along the embedding dimension
            meta_concat = torch.cat(all_meta_embeddings, dim=-1)

            # pass concatenated metadata through a linear layer, activation and another linear layer
            # --> (batchsize, embedding_size)
            # this lets the model learn how to use the metadata features & prevents overfitting
            meta_l1 = self.combined_metadata_linear1(meta_concat)

        else:
            meta_l1 = None

        if meta_l1 is not None:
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
                if padding_mask is not None:
                    # the metadata position isn't padding
                    padding_mask = torch.cat((padding_mask, torch.zeros_like(padding_mask[:, :1])), dim=1)

        # iterate over the list of TransformerEncoderLayers
        for enc_layer in self.encoder_layers:
            x = enc_layer(src=x, src_key_padding_mask=padding_mask)

        # bring embedding shape down to charge state vector size
        x = self.final_dense(x)
        # output of final_activation has shape: (batch_size, seq_length, nr_of_charge_states)
        x = self.final_activation(x)
        # calc. mean prediction per CS across sequence (dim=1) --> shape (batch_size, nr_of_charge_states)
        if padding_mask is None:
            csd_prediction = torch.mean(
                x,
                dim=1,
            )
        else:
            not_padding = (~padding_mask).unsqueeze(-1)
            csd_prediction = (x * not_padding).sum(dim=1) / not_padding.sum(dim=1)

        return csd_prediction
