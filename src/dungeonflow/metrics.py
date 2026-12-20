"""Métriques sur des plans en cases, boîtes (cx, cy, w, h)."""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from .graphs import from_record


def overlap_ratio(b: np.ndarray) -> float:
    """Aire des chevauchements deux à deux, rapportée à l'aire totale des salles."""
    lo, hi = b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2
    inter = np.clip(np.minimum(hi[:, None], hi[None]) - np.maximum(lo[:, None], lo[None]), 0, None)
    return float(np.triu(inter.prod(-1), 1).sum() / b[:, 2:].prod(-1).sum())


def mean_gap(b: np.ndarray, record: dict) -> float:
    """Distance de Manhattan moyenne entre les boîtes des salles reliées."""
    e = np.array([(q["a"], q["b"]) for q in record["edges"]])
    d = np.abs(b[e[:, 0], :2] - b[e[:, 1], :2]) - (b[e[:, 0], 2:] + b[e[:, 1], 2:]) / 2
    return float(np.clip(d, 0, None).sum(-1).mean())


def matched_error(pred: np.ndarray, ref: np.ndarray, record: dict) -> float:
    """Erreur absolue moyenne en cases, à permutation près des salles indiscernables.

    Deux culs-de-sac identiques sur la même salle sont interchangeables pour un modèle
    équivariant : on apparie donc les salles de même signature Weisfeiler-Lehman.
    """
    g = from_record(record)
    for _, _, d in g.edges(data=True):
        d["k"] = str(d["lock"] is not None)
    h = nx.weisfeiler_lehman_subgraph_hashes(g, edge_attr="k", node_attr="type", iterations=len(g))
    sig = np.array([h[i][-1] for i in range(len(g))])
    cost = np.abs(pred[:, None] - ref[None]).mean(-1)
    i, j = linear_sum_assignment(cost + 1e6 * (sig[:, None] != sig[None]))
    return float(cost[i, j].mean())
