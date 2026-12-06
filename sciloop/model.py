"""Surrogate model.

Source: notebook cell 9 (identical to cells 58, 71, 89, 93). The module and
parameter names must not change: checkpoints are bare state_dicts keyed by
them (input_projection.*, encoder.layers.{0,1}.*, regression_head.{0,1,4}.*).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AtomTransformer(nn.Module):
    def __init__(
        self,
        input_dim=128,
        d_model=128,
        n_heads=4,
        n_layers=2,
        dropout=0.1
    ):
        super().__init__()

        self.input_projection = nn.Linear(
            input_dim, d_model
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers
        )

        self.regression_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x, mask):
        x = self.input_projection(x)
        x = self.encoder(
            x,
            src_key_padding_mask=~mask
        )

        mask_float = mask.unsqueeze(-1).float()

        pooled = (
            (x * mask_float).sum(dim=1)
            / mask_float.sum(dim=1).clamp(min=1.0)
        )

        return self.regression_head(pooled).squeeze(-1)


def load_model(checkpoint, device):
    """cell 9: construct a fresh model, then load a bare state_dict.

    Construction consumes torch RNG before the weights are overwritten; this
    ordering is kept so seeded training reproduces cell 9's random streams.
    """
    model = AtomTransformer().to(device)

    state = torch.load(
        checkpoint,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state)
    return model


def configure_backend(allow_tf32: bool) -> None:
    """cell 9 set these flags at import time on the A100."""
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
