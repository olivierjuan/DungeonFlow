"""Champ de vitesse : transformer équivariant par permutation des salles."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .data import TOKEN_TYPES, rel_spec
from .graphs import TYPES


def center(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Annule le padding et retire la translation globale des positions."""
    m = mask[..., None].to(x.dtype)
    mean = (x[..., :2] * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)
    return torch.cat([x[..., :2] - mean, x[..., 2:]], -1) * m


def time_features(t: torch.Tensor, dim: int) -> torch.Tensor:
    freq = torch.exp(-math.log(1e4) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = 1000 * t[:, None] * freq
    return torch.cat([a.cos(), a.sin()], -1)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, n_rel: int):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        # Biais d'attention par relation. Un produit avec un one-hot plutôt qu'un
        # nn.Embedding : sur MPS, le gradient d'un embedding accumule les B·N² indices
        # dans n_rel lignes, et passe de 8 à 190 ms par pas dès qu'il est non nul.
        self.rel_bias = nn.Linear(n_rel, heads, bias=False)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.ada = nn.Linear(dim, 6 * dim)
        for layer in (self.ada, self.rel_bias):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, h, rel_onehot, mask, c):
        B, N, D = h.shape
        s1, b1, g1, s2, b2, g2 = self.ada(c)[:, None].chunk(6, -1)
        q, k, v = (
            self.qkv(self.n1(h) * (1 + s1) + b1)
            .view(B, N, 3, self.heads, D // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        # Biais additif : -inf interdit de regarder une salle de padding.
        bias = self.rel_bias(rel_onehot).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        h = h + g1 * self.out(a.transpose(1, 2).reshape(B, N, D))
        return h + g2 * self.mlp(self.n2(h) * (1 + s2) + b2)


class VelocityField(nn.Module):
    """`corridors=True` : les couloirs sont des éléments, avec leur type et les relations
    du graphe subdivisé (voir `data.with_corridors`)."""

    def __init__(self, dim: int = 128, depth: int = 6, heads: int = 8, corridors: bool = False):
        super().__init__()
        self.dim, self.corridors = dim, corridors
        self.n_rel = rel_spec(corridors)[2]
        self.inp = nn.Linear(4, dim)
        self.type_emb = nn.Embedding(len(TOKEN_TYPES) if corridors else len(TYPES), dim)
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU())
        self.blocks = nn.ModuleList(Block(dim, heads, self.n_rel) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 4)
        nn.init.zeros_(self.head.weight), nn.init.zeros_(self.head.bias)

    def forward(self, t, x, types, rel, mask):
        h = self.inp(x) + self.type_emb(types)
        c = self.time(time_features(t, self.dim))
        rel_onehot = F.one_hot(rel, self.n_rel).to(x.dtype)
        for b in self.blocks:
            h = b(h, rel_onehot, mask, c)
        return center(self.head(self.norm(h)), mask)


def load_checkpoint(path: str, dev: str) -> VelocityField:
    """Recharge un modèle de `train.py` ; les checkpoints sans l'option `corridors` (v0)
    sont des modèles sans couloirs."""
    ck = torch.load(path, map_location=dev)
    a = ck["args"]
    model = VelocityField(a["dim"], a["depth"], corridors=a.get("corridors", False)).to(dev).eval()
    model.load_state_dict(ck["model"])
    return model
