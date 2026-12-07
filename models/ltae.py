"""Lightweight Temporal Attention Encoder (LTAE2d) for image sequences.

Adapted from utae-paps (https://github.com/VSainteuf/utae-paps,
commit 987874e27a98bb399277f2d55eb010744d26f881, MIT License,
Copyright (c) 2021 VSainteuf). See THIRD_PARTY_NOTICES for details.
Modifications: input GroupNorm statistics are computed over valid (unpadded)
time steps only (identical to nn.GroupNorm when sequences have no padding).
"""

import copy

import numpy as np
import torch
import torch.nn as nn

from models.blocks import PositionalEncoder


class _MultiHeadAttention2d(nn.Module):
    """utae-paps MultiHeadAttention + ScaledDotProductAttention."""

    def __init__(self, n_head, d_k, d_in):
        super().__init__()
        self.n_head, self.d_k, self.d_in = n_head, d_k, d_in
        self.Q = nn.Parameter(torch.zeros((n_head, d_k)))
        nn.init.normal_(self.Q, mean=0, std=np.sqrt(2.0 / d_k))
        self.fc1_k = nn.Linear(d_in, n_head * d_k)
        nn.init.normal_(self.fc1_k.weight, mean=0, std=np.sqrt(2.0 / d_k))
        self.temperature = np.power(d_k, 0.5)
        self.dropout = nn.Dropout(0.1)

    def forward(self, v, pad_mask=None):
        d_k, n_head = self.d_k, self.n_head
        sz_b, seq_len, _ = v.size()
        q = torch.stack([self.Q for _ in range(sz_b)], dim=1).view(-1, d_k)
        k = self.fc1_k(v).view(sz_b, seq_len, n_head, d_k)
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, seq_len, d_k)
        if pad_mask is not None:
            pad_mask = pad_mask.repeat((n_head, 1))
        v = torch.stack(v.split(v.shape[-1] // n_head, dim=-1)).view(n_head * sz_b, seq_len, -1)
        attn = torch.matmul(q.unsqueeze(1), k.transpose(1, 2)) / self.temperature
        if pad_mask is not None:
            attn = attn.masked_fill(pad_mask.unsqueeze(1), -1e3)
        attn = self.dropout(torch.softmax(attn, dim=2))
        output = torch.matmul(attn, v)
        attn = attn.view(n_head, sz_b, 1, seq_len).squeeze(dim=2)
        output = output.view(n_head, sz_b, 1, self.d_in // n_head).squeeze(dim=2)
        return output, attn


def masked_group_norm(norm: nn.GroupNorm, x: torch.Tensor, pad_mask=None) -> torch.Tensor:
    """nn.GroupNorm on (N, C, T) with the statistics of the steps where
    pad_mask (N, T) is False; padded steps are returned as 0."""
    if pad_mask is None:
        return norm(x)
    n, c, t = x.shape
    groups = norm.num_groups
    keep = (~pad_mask).to(x.dtype)[:, None, None, :]                 # (N, 1, 1, T)
    xg = x.view(n, groups, c // groups, t)
    count = (keep.sum(dim=(2, 3), keepdim=True) * (c // groups)).clamp(min=1.0)
    mean = (xg * keep).sum(dim=(2, 3), keepdim=True) / count
    var = (((xg - mean) * keep) ** 2).sum(dim=(2, 3), keepdim=True) / count
    out = ((xg - mean) * torch.rsqrt(var + norm.eps) * keep).view(n, c, t)
    if norm.affine:
        out = (out * norm.weight[None, :, None] + norm.bias[None, :, None]) * keep.view(n, 1, t)
    return out


class LTAE2d(nn.Module):
    def __init__(self, in_channels=128, n_head=16, d_k=4, mlp=(256, 128), dropout=0.2,
                 d_model=256, T=1000, return_att=False, positional_encoding=True):
        super().__init__()
        self.in_channels = in_channels
        self.mlp_dims = list(copy.deepcopy(mlp))
        self.return_att = return_att
        self.n_head = n_head
        if d_model is not None:
            self.d_model = d_model
            self.inconv = nn.Conv1d(in_channels, d_model, 1)
        else:
            self.d_model, self.inconv = in_channels, None
        assert self.mlp_dims[0] == self.d_model
        self.positional_encoder = (PositionalEncoder(self.d_model // n_head, period=T, repeat=n_head)
                                   if positional_encoding else None)
        self.attention_heads = _MultiHeadAttention2d(n_head=n_head, d_k=d_k, d_in=self.d_model)
        self.in_norm = nn.GroupNorm(num_groups=n_head, num_channels=self.in_channels)
        self.out_norm = nn.GroupNorm(num_groups=n_head, num_channels=self.mlp_dims[-1])
        layers = []
        for i in range(len(self.mlp_dims) - 1):
            layers += [nn.Linear(self.mlp_dims[i], self.mlp_dims[i + 1]),
                       nn.BatchNorm1d(self.mlp_dims[i + 1]), nn.ReLU()]
        self.mlp = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, batch_positions=None, pad_mask=None):
        sz_b, seq_len, d, h, w = x.shape
        if pad_mask is not None:
            pad_mask = pad_mask[:, :, None, None].expand(-1, -1, h, w)
            pad_mask = pad_mask.permute(0, 2, 3, 1).contiguous().view(sz_b * h * w, seq_len)
        out = x.permute(0, 3, 4, 1, 2).contiguous().view(sz_b * h * w, seq_len, d)
        out = masked_group_norm(self.in_norm, out.permute(0, 2, 1), pad_mask).permute(0, 2, 1)
        if self.inconv is not None:
            out = self.inconv(out.permute(0, 2, 1)).permute(0, 2, 1)
        if self.positional_encoder is not None:
            bp = batch_positions[:, :, None, None].expand(-1, -1, h, w)
            bp = bp.permute(0, 2, 3, 1).contiguous().view(sz_b * h * w, seq_len)
            out = out + self.positional_encoder(bp.float())
        out, attn = self.attention_heads(out, pad_mask=pad_mask)
        out = out.permute(1, 0, 2).contiguous().view(sz_b * h * w, -1)
        out = self.out_norm(self.dropout(self.mlp(out)))
        out = out.view(sz_b, h, w, -1).permute(0, 3, 1, 2)
        attn = attn.view(self.n_head, sz_b, h, w, seq_len).permute(0, 1, 4, 2, 3)
        return (out, attn) if self.return_att else out
