"""PyTorch Positional Encoding Layer for Transformer models

Author: Ayla Schröder
"""

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Positional encoding class for Transformer models

    used to inject the position information of each token in the input sequence.
    It uses sine and cosine functions of different frequencies to generate the positional encoding.

    Initialization:

    Args:
        d_model: dimension of the model's input / the embedding dimensionality.
        max_seq_length: maximum length of the sequence for which positional encodings are pre-computed.

    forward:

        Args:
            x: input tensor of shape (batch_size, seq_length, d_model).

        Returns:
            x: input tensor with positional encodings added.

    Author: Ayla Schröder
    """

    def __init__(self, d_model: int, max_seq_length: int):
        """initializes the PositionalEncoding class

        Args:
            d_model (int): dimension of the model's input.
            max_seq_length (int): maximum length of the sequence for which positional encodings are pre-computed.

        Author: Ayla Schröder
        """
        super(PositionalEncoding, self).__init__()
        # A tensor filled with zeros, which will be populated with positional encodings.
        pe = torch.zeros(max_seq_length, d_model)
        # A tensor containing the position indices for each position in the sequence.
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        # A term used to scale the position indices in a specific way.
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        )

        # The sine function is applied to the even indices and the cosine function to the odd indices of pe.
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # pe is registered as a buffer, which means it will be part of the module's state but will not be considered a trainable parameter.
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """adds the positional encodings to the input x

        adds information about the position of tokens within the sequence. Since the transformer model lacks inherent knowledge
        of the order of tokens (due to its self-attention mechanism), this class helps the model to consider the position of tokens in the sequence.
        sinusoidal functions used are chosen to allow the model to easily learn to attend to relative positions,
        as they produce a unique and smooth encoding for each position in the sequence.
        uses the first x.size(1) elements of pe to ensure that the positional encodings match the actual sequence length of x

        Args:
            x (torch.Tensor): input tensor of shape (batch_size, seq_length, d_model).

        Returns:
            torch.Tensor: input tensor with positional encodings added.

        Author: Ayla Schröder
        """
        return x + self.pe[:, : x.size(1)]
