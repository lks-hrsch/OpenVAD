# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

# Adapted from Eval-ViT-MFCC/KWT3_vad.py of https://github.com/zhenghuatan/LibriVAD (commit
# 29234bb66e04cd98281dfa7d4667edb3ed39bbc7, MIT, Copyright (c) 2026 Ioannis Stylianou, Achintya Sarkar and
# Zheng-Hua Tan), which adapts the KWT code of https://github.com/wdjose/keyword-transformer (MIT, Copyright (c) 2021
# Williard Joshua Jose), itself adapted from the Vision Transformer of https://github.com/lucidrains/vit-pytorch (MIT,
# Copyright (c) 2020 Phil Wang). The licence text is in NOTICE. Changes: only the model classes are kept, and the
# PostNorm variant and the `pre_norm` switch are removed (see `build_model`); parameter names and the forward pass are
# unchanged.
"""The keyword transformer (KWT) the LibriVAD ViT-MFCC checkpoints were trained with."""

import torch
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import einsum, nn


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout)) if project_out else nn.Identity()

    def forward(self, x):
        h = self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=h) for t in qkv)
        dots = einsum("b h i d, b h j d -> b h i j", q, k) * self.scale
        attn = self.attend(dots)
        out = einsum("b h i j, b h j d -> b h i d", attn, v)
        return self.to_out(rearrange(out, "b h n d -> b n (h d)"))


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                        PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)),
                    ]
                )
            )

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class KWT(nn.Module):
    def __init__(
        self, input_res, patch_res, num_classes, dim, depth, heads, mlp_dim, channels, dim_head, dropout, emb_dropout
    ):
        super().__init__()
        self.num_patches = int(input_res[0] / patch_res[0] * input_res[1] / patch_res[1])
        self.patch_dim = channels * patch_res[0] * patch_res[1]
        self.to_patch_embedding = nn.Sequential(
            Rearrange("b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=patch_res[0], p2=patch_res[1]),
            nn.Linear(self.patch_dim, dim),
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.to_latent = nn.Identity()
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

    def forward(self, x):  # x: (batch, 100 frames, 39 features) -> (batch * 100, 2) logits
        x = x.permute(0, 2, 1).unsqueeze(1)  # (batch, 1, 39, 100)
        x = self.to_patch_embedding(x)  # (batch, 100, 192)
        x = x + self.pos_embedding[:, : x.shape[1]]
        x = self.transformer(self.dropout(x))
        return self.mlp_head(self.to_latent(x).reshape(-1, x.shape[2]))


def build_model() -> KWT:
    """The configuration of the released checkpoints (depth 12). Upstream passes `pre_norm='False'`, a non-empty string
    and so truthy: the trained model is the PreNorm one, which is what `Transformer` implements here."""
    return KWT([39, 100], [39, 1], 2, 192, 12, 3, 768, 1, 64, 0.1, 0.1)
