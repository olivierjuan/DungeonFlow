"""Chargement des plans, normalisation, augmentation et lots de taille variable."""
from __future__ import annotations

import json
import random

import networkx as nx
import numpy as np
import torch

from .graphs import TYPES, from_record

POS_SCALE = 20.0
SIZE_MEAN, SIZE_SCALE = 8.0, 2.0
# Relation entre deux salles : 0 = soi-même, 1..5 = nombre de sauts, 6 = plus loin,
# 7 = voisines séparées par une porte verrouillée.
FAR, LOCKED, N_REL = 6, 7, 8


def load(path: str) -> list[dict]:
    """Lit les plans réussis ; les échecs du générateur (`rooms` nul) sont ignorés."""
    with open(path) as f:
        return [r for r in map(json.loads, f) if r["rooms"]]


def split_by_graph(records: list[dict], test_frac: float = 0.1, seed: int = 0):
    """Sépare par graphe, jamais par plan, pour éviter la fuite vers le test."""
    ids = sorted({r["graph_id"] for r in records})
    random.Random(seed).shuffle(ids)
    test = set(ids[: max(1, round(len(ids) * test_frac))])
    return [r for r in records if r["graph_id"] not in test], [
        r for r in records if r["graph_id"] in test
    ]


def boxes(r: dict) -> np.ndarray:
    """(centre x, centre y, largeur, hauteur) en cases."""
    b = np.array([[q["x"], q["y"], q["w"], q["h"]] for q in r["rooms"]], dtype=np.float32)
    b[:, :2] += b[:, 2:] / 2
    return b


def normalize(b: np.ndarray) -> np.ndarray:
    out = b.copy()
    out[:, :2] = (b[:, :2] - b[:, :2].mean(0)) / POS_SCALE
    out[:, 2:] = (b[:, 2:] - SIZE_MEAN) / SIZE_SCALE
    return out


def denormalize(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x[..., :2] * POS_SCALE, x[..., 2:] * SIZE_SCALE + SIZE_MEAN], -1)


def augment(b: np.ndarray, k: int) -> np.ndarray:
    """Applique la k-ième des 8 symétries du carré."""
    out = b.copy()
    if k & 1:
        out[:, 0] *= -1
    if k & 2:
        out[:, 1] *= -1
    if k & 4:
        out = out[:, [1, 0, 3, 2]]
    return out


def relations(r: dict) -> np.ndarray:
    g = from_record(r)
    n = len(g)
    rel = np.full((n, n), FAR, dtype=np.int64)
    for i, dist in nx.all_pairs_shortest_path_length(g, cutoff=FAR):
        for j, d in dist.items():
            rel[i, j] = d
    for a, b, d in g.edges(data=True):
        if d["lock"] is not None:
            rel[a, b] = rel[b, a] = LOCKED
    return rel


class Dungeons(torch.utils.data.Dataset):
    def __init__(self, records: list[dict], train: bool = True):
        self.train = train
        cache: dict[int, tuple] = {}
        self.items = []
        for r in records:
            if r["graph_id"] not in cache:
                cache[r["graph_id"]] = (
                    np.array([TYPES.index(t) for t in r["types"]]), relations(r))
            self.items.append((normalize(boxes(r)), *cache[r["graph_id"]]))

    def __len__(self) -> int:
        return len(self.items)

    def sizes(self) -> list[int]:
        return [len(b) for b, _, _ in self.items]

    def __getitem__(self, i: int):
        b, types, rel = self.items[i]
        return (augment(b, random.randrange(8)) if self.train else b), types, rel


class SizeBatches(torch.utils.data.Sampler):
    """Lots de donjons de tailles voisines, pour limiter le padding.

    Trie par nombre de salles (ordre aléatoire à taille égale), découpe en lots, puis
    mélange l'ordre des lots. Fonctionne quelle que soit la distribution des tailles.
    """

    def __init__(self, sizes: list[int], batch_size: int, shuffle: bool = True, seed: int = 0):
        self.sizes, self.batch_size, self.shuffle = sizes, batch_size, shuffle
        self.rng = random.Random(seed)

    def __iter__(self):
        keys = [self.rng.random() if self.shuffle else 0 for _ in self.sizes]
        order = sorted(range(len(self.sizes)), key=lambda i: (self.sizes[i], keys[i]))
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if self.shuffle:
            self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return -(-len(self.sizes) // self.batch_size)


def collate(batch) -> dict[str, torch.Tensor]:
    """Complète à la taille max du lot. `mask` vaut True sur les vraies salles."""
    n = max(len(b) for b, _, _ in batch)
    x = torch.zeros(len(batch), n, 4)
    types = torch.zeros(len(batch), n, dtype=torch.long)
    rel = torch.full((len(batch), n, n), FAR)
    mask = torch.zeros(len(batch), n, dtype=torch.bool)
    for i, (b, t, r) in enumerate(batch):
        m = len(b)
        x[i, :m] = torch.from_numpy(b)
        types[i, :m] = torch.from_numpy(t)
        rel[i, :m, :m] = torch.from_numpy(r)
        mask[i, :m] = True
    return {"x": x, "types": types, "rel": rel, "mask": mask}
