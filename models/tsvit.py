"""Temporo-Spatial Vision Transformer (TSViT) for dense SITS segmentation.

Adapted from DeepSatModels (https://github.com/michaeltrs/DeepSatModels,
commit 53e655936be088522ec419b3ead38684c20ae1ec, Apache License 2.0,
Copyright (c) 2023 Michail Tarasiou). See LICENSE and THIRD_PARTY_NOTICES.

NOTICE OF MODIFICATIONS (per Apache License 2.0 Section 4(b)):
  - Removed einops dependency using standard PyTorch tensor operations.
  - Replaced explicit einsum + softmax with PyTorch scaled_dot_product_attention.
  - Added key padding masks to temporal self-attention for variable-length padded
    batches (identical to upstream when sequences have no padding).
  - Read day-of-year indices directly from dataset date coordinates and added
    TSViTSpatial to accept compressed K-window maps from TCM + SPS.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


SDPA_ROWS = 32768          # sequences x heads per scaled_dot_product_attention call


class PatchRearrange(nn.Module):
    """Rearrange b t c (h p1) (w p2) -> (b h w) t (p1 p2 c) without einops dependency."""

    def __init__(self, p: int):
        super().__init__()
        self.p = p

    def forward(self, x):
        b, t, c, hh, ww = x.shape
        p = self.p
        x = x.reshape(b, t, c, hh // p, p, ww // p, p)                   # b t c h p1 w p2
        x = x.permute(0, 3, 5, 1, 4, 6, 2)                                # b h w t p1 p2 c
        return x.reshape(b * (hh // p) * (ww // p), t, p * p * c)


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout)) if project_out else nn.Identity()

    def forward(self, x, key_mask=None):
        """x: (B, N, dim); key_mask: (B, N) bool where True indicates valid positions (or None)."""
        b, n, _ = x.shape
        q, k, v = (t.reshape(b, n, self.heads, -1).transpose(1, 2) for t in self.to_qkv(x).chunk(3, dim=-1))
        mask = None if key_mask is None else key_mask[:, None, None, :]
        # at most SDPA_ROWS sequences per call: with patch 2 the temporal encoder sees 4 x 4,096 sequences x 4 heads =
        # 65,536, exceeding the CUDA 65,535 grid limit in older PyTorch attention kernels;
        # the sequences are independent, so the result is the same (exact numerical equivalence)
        step = max(1, SDPA_ROWS // self.heads)
        outs = [F.scaled_dot_product_attention(q[i:i + step], k[i:i + step], v[i:i + step], scale=self.scale,
                                               attn_mask=None if mask is None else mask[i:i + step])
                for i in range(0, b, step)]                                    # torch >= 2.1
        out = outs[0] if len(outs) == 1 else torch.cat(outs)
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)),
            ]))

    def forward(self, x, key_mask=None):
        for attn, ff in self.layers:
            x = attn(x, key_mask=key_mask) + x
            x = ff(x) + x
        return self.norm(x)


class TSViT(nn.Module):
    """forward(x (B, T, C, H, W), doy (B, T) in 0..365, valid (B, T)) -> logits (B, K, H, W)."""

    def __init__(self, img_res=128, patch_size=4, num_classes=19, channels=10, dim=128, temporal_depth=4,
                 spatial_depth=4, heads=4, dim_head=32, scale_dim=4, dropout=0.0, emb_dropout=0.0):
        super().__init__()
        self.image_size, self.patch_size, self.num_classes, self.dim = img_res, patch_size, num_classes, dim
        self.num_patches_1d = img_res // patch_size
        num_patches = self.num_patches_1d ** 2
        patch_dim = channels * patch_size ** 2
        self.to_patch_embedding = nn.Sequential(PatchRearrange(patch_size), nn.Linear(patch_dim, dim))
        self.to_temporal_embedding_input = nn.Linear(366, dim)
        self.temporal_token = nn.Parameter(torch.randn(1, num_classes, dim))
        self.temporal_transformer = Transformer(dim, temporal_depth, heads, dim_head, dim * scale_dim, dropout)
        self.space_pos_embedding = nn.Parameter(torch.randn(1, num_patches, dim))
        self.space_transformer = Transformer(dim, spatial_depth, heads, dim_head, dim * scale_dim, dropout)
        self.dropout = nn.Dropout(emb_dropout)
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, patch_size ** 2))

    def forward(self, x, doy, valid=None, mask_padding=True):
        b, t = x.shape[:2]
        n1, k, p = self.num_patches_1d, self.num_classes, self.patch_size
        xt = F.one_hot(doy.long().clamp(0, 365), num_classes=366).to(x.dtype).reshape(-1, 366)
        temporal_pos_embedding = self.to_temporal_embedding_input(xt).reshape(b, t, self.dim)
        x = self.to_patch_embedding(x)                                    # (B N, T, d)
        x = x.reshape(b, -1, t, self.dim)
        x = x + temporal_pos_embedding.unsqueeze(1)
        x = x.reshape(-1, t, self.dim)
        x = torch.cat((self.temporal_token.expand(x.shape[0], -1, -1), x), dim=1)
        key_mask = None
        if mask_padding and valid is not None and not bool(valid.all()):
            frames = valid.bool().repeat_interleave(n1 * n1, dim=0)        # (B N, T)
            key_mask = torch.cat([frames.new_ones(frames.shape[0], k), frames], dim=1)
        x = self.temporal_transformer(x, key_mask=key_mask)
        x = x[:, :k]
        x = x.reshape(b, n1 * n1, k, self.dim).permute(0, 2, 1, 3).reshape(b * k, n1 * n1, self.dim)
        x = x + self.space_pos_embedding
        x = self.dropout(x)
        x = self.space_transformer(x)
        x = self.mlp_head(x.reshape(-1, self.dim))
        x = x.reshape(b, k, n1, n1, p, p).permute(0, 1, 2, 4, 3, 5)       # b c h1 p1 w1 p2
        return x.reshape(b, k, n1 * p, n1 * p)


class TSViTSpatial(nn.Module):
    """Spatial TSViT decoder where TCM replaces the temporal encoder: (B, K, d, H, W) -> (B, n, H, W).

    Concatenates the K anchor-ordered window maps along channels, projects to dim via 1x1 conv + BN + ReLU,
    applies patch embedding + spatial positional embedding + 4-layer spatial Transformer (4 heads x 32),
    and projects each patch token to per-pixel class logits.
    """

    def __init__(self, img_res=128, patch_size=4, num_classes=19, slots=4, channels=64, dim=128, spatial_depth=4,
                 heads=4, dim_head=32, scale_dim=4, dropout=0.0, emb_dropout=0.0):
        super().__init__()
        self.image_size, self.patch_size, self.num_classes, self.dim = img_res, patch_size, num_classes, dim
        self.num_patches_1d = img_res // patch_size
        self.channel_reduce = nn.Sequential(nn.Conv2d(slots * channels, dim, kernel_size=1), nn.BatchNorm2d(dim),
                                            nn.ReLU())
        self.to_patch_embedding = nn.Linear(patch_size ** 2 * dim, dim)
        self.space_pos_embedding = nn.Parameter(torch.randn(1, self.num_patches_1d ** 2, dim))
        self.space_transformer = Transformer(dim, spatial_depth, heads, dim_head, dim * scale_dim, dropout)
        self.dropout = nn.Dropout(emb_dropout)
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes * patch_size ** 2))

    def forward(self, maps):
        b, k, d, hh, ww = maps.shape
        p, n1, n = self.patch_size, self.num_patches_1d, self.num_classes
        x = self.channel_reduce(maps.reshape(b, k * d, hh, ww))           # (B, dim, H, W)
        x = x.reshape(b, self.dim, n1, p, n1, p).permute(0, 2, 4, 3, 5, 1).reshape(b, n1 * n1, p * p * self.dim)
        x = self.to_patch_embedding(x) + self.space_pos_embedding
        x = self.space_transformer(self.dropout(x))
        x = self.mlp_head(x)                                              # (B, N, n p²)
        x = x.reshape(b, n1, n1, n, p, p).permute(0, 3, 1, 4, 2, 5)      # b n h1 p1 w1 p2
        return x.reshape(b, n, n1 * p, n1 * p)
