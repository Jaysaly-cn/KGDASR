# SPDX-License-Identifier: MIT
"""Frozen-trajectory residual prediction and thermal stage pooling."""

import torch
import torch.nn as nn


class PhysicsConditionedResidual(nn.Module):
    """Predict a yield residual from weather, rollout states, and static context."""

    def __init__(
        self,
        seq_dim,
        static_dim,
        d_model=96,
        nhead=4,
        num_layers=2,
        dropout=0.2,
        model_type="transformer",
    ):
        super().__init__()
        self.model_type = str(model_type).lower()
        if self.model_type not in {"transformer", "lstm"}:
            raise ValueError("model_type must be transformer or lstm")
        self.input_proj = nn.Linear(seq_dim, d_model)
        self.static_proj = nn.Sequential(
            nn.LayerNorm(static_dim),
            nn.Linear(static_dim, d_model),
            nn.GELU(),
        )
        self.crop_embed = nn.Embedding(256, d_model // 4)

        if self.model_type == "lstm":
            self.encoder = nn.LSTM(
                d_model,
                d_model,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.pos_embed = None
        else:
            self.model_type = "transformer"
            self.pos_embed = nn.Parameter(torch.randn(1, 400, d_model) * 0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

        # Four interpretable stage summaries: establishment, vegetative,
        # reproductive, grain-fill. Each stage pools the encoded sequence.
        self.stage_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
        )
        fused_dim = d_model * 3 + d_model // 4
        self.shared = nn.Sequential(
            nn.Linear(fused_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
        )
        self.corn_head = nn.Linear(d_model // 2, 1)
        self.soy_head = nn.Linear(d_model // 2, 1)

    def forward(self, seq, static, crop_code, stage_masks):
        if self.pos_embed is not None and seq.shape[1] > self.pos_embed.size(1):
            raise ValueError("The Transformer supports at most 400 time steps")
        x = self.input_proj(seq)
        if self.model_type == "lstm":
            encoded, _ = self.encoder(x)
        else:
            encoded = self.encoder(x + self.pos_embed[:, : seq.size(1), :])

        seq_feat = encoded.mean(dim=1)
        stage_masks = stage_masks.to(dtype=encoded.dtype, device=encoded.device)
        weights = stage_masks / stage_masks.sum(dim=1, keepdim=True).clamp_min(1.0)
        stage_feat = torch.einsum("bth,bts->bsh", encoded, weights).flatten(1)
        crop_feat = self.crop_embed(crop_code.long().clamp(0, 255))
        fused = torch.cat(
            [seq_feat, self.stage_proj(stage_feat), self.static_proj(static), crop_feat],
            dim=-1,
        )
        hidden = self.shared(fused)
        corn = self.corn_head(hidden).squeeze(-1)
        soy = self.soy_head(hidden).squeeze(-1)
        return torch.where(crop_code.long() == 5, soy, corn)


def stage_masks(forcing):
    """Fixed thermal bins for readout pooling; empty bins use the global mean."""
    gdd = forcing[..., 6]
    bins = torch.stack((gdd < 150, (gdd >= 150) & (gdd < 850),
                        (gdd >= 850) & (gdd < 1300), gdd >= 1300), dim=-1)
    return (bins | ~bins.any(dim=1, keepdim=True)).to(forcing.dtype)

