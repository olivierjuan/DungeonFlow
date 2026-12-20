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
# Relation entre deux éléments : 0 = soi-même, 1..FAR-1 = nombre de sauts dans le graphe,
# FAR = plus loin, LOCKED = voisins par une arête verrouillée.
# Sans couloirs (v0) : les éléments sont les salles, sauts 1 à 5.
FAR, LOCKED, N_REL = 6, 7, 8
# Avec couloirs : graphe subdivisé salle – couloir – salle, où toute distance double. On
# garde donc deux fois plus de sauts (1 à 10) pour distinguer les salles aussi loin.
FAR_C, LOCKED_C, N_REL_C = 11, 12, 13

CORRIDOR = "couloir"
TOKEN_TYPES = TYPES + [CORRIDOR]


def rel_spec(corridors: bool) -> tuple[int, int, int]:
    return (FAR_C, LOCKED_C, N_REL_C) if corridors else (FAR, LOCKED, N_REL)


def with_corridors(r: dict) -> dict:
    """Graphe subdivisé : un élément « couloir » par arête, inséré entre ses deux salles.

    Les salles gardent leurs indices 0..n-1 ; le couloir de l'arête k a l'indice n+k, dans
    l'ordre de `edges`, qui est aussi celui des couloirs d'Edgar. Les deux demi-arêtes
    héritent du verrou de l'arête. `rooms` contient salles puis couloirs, s'ils existent.
    """
    n = len(r["types"])
    out = {"graph_id": r.get("graph_id"), "n_rooms": n,
           "types": r["types"] + [CORRIDOR] * len(r["edges"]),
           "edges": [h for k, e in enumerate(r["edges"])
                     for h in ({"a": e["a"], "b": n + k, "lock": e["lock"]},
                               {"a": n + k, "b": e["b"], "lock": e["lock"]})]}
    if r.get("rooms") and r.get("corridors"):
        out["rooms"] = r["rooms"] + r["corridors"]
    return out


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


def relations(r: dict, corridors: bool = False) -> np.ndarray:
    """Matrice des relations entre éléments (salles, puis couloirs si `corridors`)."""
    far, locked, _ = rel_spec(corridors)
    g = from_record(with_corridors(r) if corridors else r)
    n = len(g)
    rel = np.full((n, n), far, dtype=np.int64)
    for i, dist in nx.all_pairs_shortest_path_length(g, cutoff=far):
        for j, d in dist.items():
            rel[i, j] = min(d, far)
    for a, b, d in g.edges(data=True):
        if d["lock"] is not None:
            rel[a, b] = rel[b, a] = locked
    return rel


def graph_inputs(r: dict, corridors: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Types des éléments (indices dans TOKEN_TYPES) et relations, pour un graphe."""
    types = with_corridors(r)["types"] if corridors else r["types"]
    return np.array([TOKEN_TYPES.index(t) for t in types]), relations(r, corridors)


def element_boxes(r: dict, corridors: bool = False) -> np.ndarray:
    """Boîtes centrées des éléments d'un plan : salles, puis couloirs si `corridors`."""
    return boxes(with_corridors(r)) if corridors else boxes(r)


class Dungeons(torch.utils.data.Dataset):
    def __init__(self, records: list[dict], train: bool = True, corridors: bool = False):
        self.train = train
        cache: dict[int, tuple] = {}
        self.items = []
        for r in records:
            if r["graph_id"] not in cache:
                cache[r["graph_id"]] = graph_inputs(r, corridors)
            self.items.append((normalize(element_boxes(r, corridors)), *cache[r["graph_id"]]))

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
