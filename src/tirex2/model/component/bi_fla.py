# Copyright (c) NXAI GmbH.
# Licensed under the Apache License, Version 2.0; see LICENSE for details.

"""Bidirectional Flash-Linear-Attention (FLA) drop-in time mixer matching BiXLSTM."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .feedforward import FeedForward
from .norm import RMSNorm

FLA_MODEL_TYPES: dict[str, str] = {
    "bi-gdn": "gdn",
    "bi-kda": "kda",
    "bi-gla": "gla",
    "bi-hgrn2": "hgrn2",
    "bi-deltanet": "deltanet",
    "bi-gsa": "gsa",
    "bi-gdn2": "gdn2",
    "bi-comba": "comba",
    "bi-rwkv7": "rwkv7",
    "bi-mamba2": "mamba2",
}


def _build_fla_cell(
    cell_type: str,
    embedding_dim: int,
    num_heads: int,
    block_idx: int,
    fla_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    """Lazily instantiate an FLA sequence-mixing layer matched to ``embedding_dim`` and ``num_heads``."""
    extra = dict(fla_kwargs or {})
    assert embedding_dim % num_heads == 0, (
        f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})"
    )
    head_dim = embedding_dim // num_heads

    match cell_type:
        case "gdn":
            from fla.layers.gated_deltanet import GatedDeltaNet

            defaults: dict[str, Any] = dict(
                hidden_size=embedding_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                expand_v=1.0,
                mode="chunk",
                use_gate=True,
                use_short_conv=True,
                layer_idx=block_idx,
            )
            defaults.update(extra)
            return GatedDeltaNet(**defaults)
        case "kda":
            from fla.layers.kda import KimiDeltaAttention

            defaults = dict(
                hidden_size=embedding_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                mode="chunk",
                use_short_conv=True,
                layer_idx=block_idx,
            )
            defaults.update(extra)
            return KimiDeltaAttention(**defaults)
        case "gla":
            from fla.layers.gla import GatedLinearAttention

            defaults = dict(
                hidden_size=embedding_dim,
                num_heads=num_heads,
                expand_k=0.5,
                expand_v=1.0,
                mode="chunk",
                use_output_gate=True,
                layer_idx=block_idx,
            )
            defaults.update(extra)
            return GatedLinearAttention(**defaults)
        case "hgrn2":
            from fla.layers.hgrn2 import HGRN2Attention

            defaults = dict(
                hidden_size=embedding_dim,
                num_heads=num_heads,
                mode="chunk",
                layer_idx=block_idx,
            )
            defaults.update(extra)
            return HGRN2Attention(**defaults)
        case "deltanet":
            from fla.layers.delta_net import DeltaNet

            defaults = dict(
                hidden_size=embedding_dim,
                num_heads=num_heads,
                mode="chunk",
                use_short_conv=True,
                layer_idx=block_idx,
            )
            defaults.update(extra)
            return DeltaNet(**defaults)
        case "gsa":
            from fla.layers.gsa import GatedSlotAttention

            defaults = dict(
                hidden_size=embedding_dim,
                num_heads=num_heads,
                mode="chunk",
                layer_idx=block_idx,
            )
            defaults.update(extra)
            return GatedSlotAttention(**defaults)
        case "gdn2":
            from fla.layers.gdn2 import GatedDeltaNet2

            defaults = dict(
                hidden_size=embedding_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                expand_v=1.0,
                mode="chunk",
                layer_idx=block_idx,
            )
            defaults.update(extra)
            return GatedDeltaNet2(**defaults)
        case "comba":
            from fla.layers.comba import Comba

            defaults = dict(
                hidden_size=embedding_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                expand_v=1.0,
                mode="chunk",
                layer_idx=block_idx,
            )
            defaults.update(extra)
            return Comba(**defaults)
        case "rwkv7":
            from fla.layers.rwkv7 import RWKV7Attention

            defaults = dict(
                hidden_size=embedding_dim,
                num_heads=num_heads,
                mode="chunk",
                layer_idx=block_idx,
            )
            defaults.update(extra)
            return RWKV7Attention(**defaults)
        case "mamba2":
            from fla.layers.mamba2 import Mamba2

            defaults = dict(
                hidden_size=embedding_dim,
                num_heads=num_heads,
                head_dim=head_dim,
                layer_idx=block_idx,
            )
            defaults.update(extra)
            return Mamba2(**defaults)
        case _:
            raise ValueError(f"Unknown FLA cell type {cell_type!r}. Supported: {sorted(set(FLA_MODEL_TYPES.values()))}")


class BiFLA(nn.Module):
    """Bidirectional FLA block mirroring :class:`BiXLSTM` for controlled TiRex-2 ablations.

    Architecture matches ``BiXLSTM`` 1-for-1:
      - Pre-RMSNorm -> forward FLA cell on all variates + weight-shared reverse FLA cell on known covariates
      - Concatenate ``[fwd, rev]`` for known covariates and downproject ``2D -> D`` with dropout
      - Residual connection around time mixing
      - Pre-RMSNorm -> SwiGLU ``FeedForward`` -> residual connection
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        block_idx: int,
        num_blocks: int,
        cell_type: str,
        dropout: float = 0.0,
        fla_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.cell_type = cell_type
        self.block_idx = block_idx
        self.num_blocks = num_blocks
        self.norm_lstm = RMSNorm(embedding_dim, eps=1e-6)
        self.fwd_cell = _build_fla_cell(
            cell_type=cell_type,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            block_idx=block_idx,
            fla_kwargs=fla_kwargs,
        )
        self.combination = nn.Linear(2 * embedding_dim, embedding_dim, bias=False)
        self.combination_dropout = nn.Dropout(dropout)
        self.norm_ffn = RMSNorm(embedding_dim, eps=1e-6)
        self.ffn = FeedForward(embedding_dim)

    @property
    def rev_cell(self) -> nn.Module:
        """The reverse direction shares the forward cell, matching BiXLSTM."""
        return self.fwd_cell

    def _run_cell(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fwd_cell(x)
        if isinstance(out, tuple):
            return out[0]
        return out

    def forward(self, x: torch.Tensor, reverse_idx: torch.Tensor, state=None):
        """Run bidirectional FLA time mixing; ``reverse_idx`` selects known-future covariates."""
        x_norm = self.norm_lstm(x)
        x_fwd = self._run_cell(x_norm)

        if reverse_idx.numel() > 0:
            x_rev_in = torch.flip(x_norm[reverse_idx], dims=(1,)).contiguous()
            x_rev_out = self._run_cell(x_rev_in)
            x_rev = torch.flip(x_rev_out, dims=(1,))
            x_shared = torch.cat([x_fwd[reverse_idx], x_rev], dim=-1)
            x_shared = self.combination_dropout(self.combination(x_shared))
            out = x_fwd.to(x.dtype).clone()
            out[reverse_idx] = x_shared.to(x.dtype)
        else:
            out = x_fwd.to(x.dtype)

        out = x + out
        out = out + self.ffn(self.norm_ffn(out))
        return out, None
