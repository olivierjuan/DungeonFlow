"""Métriques sur des plans en cases.

Deux représentations :
- boîtes centrées `(cx, cy, w, h)` en flottants, sortie brute des modèles (`data.boxes`) ;
- boîtes entières `(x, y, w, h)`, coin bas-gauche, après accrochage à la grille (`snap`).

Les définitions de validité suivent les gabarits d'Edgar (`edgar_gen/Program.cs`) :
porte de 1 case à au moins 1 case de chaque coin, couloirs droits de largeur 1.
"""
from __future__ import annotations

from functools import lru_cache
from math import comb

import networkx as nx
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .data import augment
from .graphs import from_record

DOOR, CORNER = 1, 1  # longueur de porte, distance minimale aux coins
MIN_SIDE = DOOR + 2 * CORNER  # plus petit côté qui peut recevoir une porte
MAX_CORRIDOR = 6  # plus long couloir d'Edgar ; 0 = salles accolées, porte directe


# --- Mesures continues, avant accrochage -------------------------------------------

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


# --- Accrochage et validité ---------------------------------------------------------

def snap(b: np.ndarray) -> np.ndarray:
    """Boîtes centrées flottantes → boîtes entières (x, y, w, h), par arrondi.

    Les tailles sont arrondies d'abord, puis le coin. Une boîte déjà entière (Edgar)
    est inchangée.
    """
    wh = np.rint(b[:, 2:])
    xy = np.rint(b[:, :2] - wh / 2)
    return np.concatenate([xy, wh], 1).astype(np.int64)


def _overlaps(r: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Intersection d'intérieur non vide entre `r` (4,) et chaque boîte de `boxes` (n, 4).

    Des boîtes qui se touchent par un côté ne se chevauchent pas.
    """
    lo = np.maximum(r[:2], boxes[:, :2])
    hi = np.minimum(r[:2] + r[2:], boxes[:, :2] + boxes[:, 2:])
    return ((hi - lo) > 0).all(1)


def edge_options(s: np.ndarray, a: int, b: int) -> tuple[bool, list[tuple[int, int, int, int]]]:
    """Façons de relier les salles a et b du plan accroché `s`.

    Renvoie (porte directe possible, couloirs candidats). Un couloir candidat est droit,
    de largeur 1 et de longueur 1 à MAX_CORRIDOR ; ses deux bouts touchent a et b sur une
    porte valide pour chacune ; il ne chevauche aucune autre salle.
    """
    direct, corridors = False, []
    others = np.delete(s, [a, b], 0)
    for ax in (0, 1):  # 0 : couloir horizontal (salles côte à côte), 1 : vertical
        o = 1 - ax
        p, q = (a, b) if s[a, ax] <= s[b, ax] else (b, a)
        gap = s[q, ax] - (s[p, ax] + s[p, ax + 2])
        if not 0 <= gap <= MAX_CORRIDOR:
            continue
        lo = max(s[p, o], s[q, o]) + CORNER
        hi = min(s[p, o] + s[p, o + 2], s[q, o] + s[q, o + 2]) - CORNER - DOOR
        if lo > hi:
            continue
        if gap == 0:
            direct = True
            continue
        for d in range(lo, hi + 1):
            c = np.zeros(4, dtype=np.int64)
            c[ax], c[o], c[ax + 2], c[o + 2] = s[p, ax] + s[p, ax + 2], d, gap, DOOR
            if not _overlaps(c, others).any():
                corridors.append(tuple(int(v) for v in c))
    return direct, corridors


def _assign(options: list[list[tuple]], budget: int = 100_000) -> bool:
    """Choisit un couloir par arête sans chevauchement entre couloirs.

    Problème de satisfaction de contraintes : on le découpe en groupes d'arêtes dont les
    candidats peuvent se chevaucher, puis chaque groupe est résolu par retour arrière avec
    élagage (après chaque choix, on retire les candidats incompatibles des arêtes restantes,
    et l'on traite d'abord l'arête qui a le moins de candidats). Au-delà de `budget` choix,
    le plan est déclaré invalide : c'est conservateur, et n'arrive pas sur les plans d'Edgar.
    """
    flat = [(e, c) for e, opts in enumerate(options) for c in opts]
    if not flat:
        return all(options)
    boxes = np.array([c for _, c in flat], dtype=np.int64)
    owner = np.array([e for e, _ in flat])
    lo = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    hi = np.minimum(boxes[:, None, :2] + boxes[:, None, 2:], boxes[None, :, :2] + boxes[None, :, 2:])
    clash = ((hi - lo) > 0).all(-1) & (owner[:, None] != owner[None])
    cand = [np.flatnonzero(owner == e) for e in range(len(options))]
    if any(len(c) == 0 for c in cand):
        return False

    # Groupes d'arêtes liées par au moins un conflit possible.
    g = nx.Graph()
    g.add_nodes_from(range(len(options)))
    i, j = np.nonzero(clash)
    g.add_edges_from(zip(owner[i].tolist(), owner[j].tolist()))
    steps = 0

    def solve(live: dict[int, np.ndarray]) -> bool:
        nonlocal steps
        if not live:
            return True
        e = min(live, key=lambda k: len(live[k]))
        for c in live[e]:
            steps += 1
            if steps > budget:
                return False
            rest = {k: v[~clash[c, v]] for k, v in live.items() if k != e}
            if all(len(v) for v in rest.values()) and solve(rest):
                return True
        return False

    return all(solve({e: cand[e] for e in comp}) for comp in nx.connected_components(g))


def validity(s: np.ndarray, record: dict, corridors: list | None = None) -> tuple[bool, str]:
    """Un plan accroché est-il un donjon valide ? Renvoie (valide, raison de l'échec).

    Valide si : chaque côté de salle mesure au moins MIN_SIDE ; aucune paire de salles ne
    se chevauche ; chaque arête du graphe est réalisée, par une porte directe entre salles
    accolées ou par un couloir candidat (voir `edge_options`), sans chevauchement entre
    couloirs.

    `corridors`, une boîte entière (x, y, w, h) par arête dans l'ordre de `record["edges"]`,
    est fourni par les méthodes qui génèrent les couloirs (Edgar, modèle avec couloirs) :
    chacun doit alors être l'un des candidats de son arête. Sinon, les couloirs sont
    cherchés automatiquement.
    """
    if (s[:, 2:] < MIN_SIDE).any():
        return False, "salle trop petite"
    for i in range(len(s) - 1):
        if _overlaps(s[i], s[i + 1:]).any():
            return False, "chevauchement"
    needed = []
    for k, e in enumerate(record["edges"]):
        direct, cands = edge_options(s, e["a"], e["b"])
        if corridors is not None:
            if tuple(int(v) for v in corridors[k]) not in cands:
                return False, "couloir invalide"
            needed.append([tuple(corridors[k])])
        elif not direct:
            if not cands:
                return False, "arête non réalisable"
            needed.append(cands)
    if not _assign(needed):
        return False, "couloirs en conflit"
    return True, ""


def overlap_free(s: np.ndarray) -> bool:
    """Aucune paire de salles accrochées ne se chevauche."""
    return not any(_overlaps(s[i], s[i + 1:]).any() for i in range(len(s) - 1))


def realizable_edges(s: np.ndarray, record: dict) -> float:
    """Part des arêtes réalisables isolément (porte directe ou au moins un couloir candidat).

    Mesure graduée, utile quand la validité stricte vaut 0 : elle ignore les conflits
    entre couloirs et les chevauchements.
    """
    ok = [d or bool(c) for d, c in (edge_options(s, e["a"], e["b"]) for e in record["edges"])]
    return float(np.mean(ok)) if ok else 1.0


def corridor_boxes(r: dict) -> np.ndarray | None:
    """Couloirs d'un plan, accrochés comme les salles, ou None s'il n'en a pas."""
    if not r.get("corridors"):
        return None
    b = np.array([[q["x"], q["y"], q["w"], q["h"]] for q in r["corridors"]], dtype=np.float64)
    b[:, :2] += b[:, 2:] / 2
    return snap(b)


# --- pass@k ------------------------------------------------------------------------

def pass_at_k(n: int, c: int, k: int) -> float:
    """Estimateur sans biais de P(au moins un succès parmi k tirages) à partir de c succès
    sur n tirages (Chen et al., 2021). NaN si k > n."""
    if k > n:
        return float("nan")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


# --- Distances entre plans ---------------------------------------------------------

def wl_signature(record: dict) -> np.ndarray:
    """Signature Weisfeiler-Lehman de chaque salle : deux salles de même signature sont
    indiscernables pour un modèle équivariant (deux culs-de-sac identiques, par exemple)."""
    return _wl(_record_key(record))


def _record_key(r: dict) -> tuple:
    return tuple(r["types"]), tuple((e["a"], e["b"], e["lock"]) for e in r["edges"])


@lru_cache(maxsize=4096)
def _wl(key: tuple) -> np.ndarray:
    types, edges = key
    g = from_record({"types": list(types), "edges": [{"a": a, "b": b, "lock": l} for a, b, l in edges]})
    for _, _, d in g.edges(data=True):
        d["k"] = str(d["lock"] is not None)
    h = nx.weisfeiler_lehman_subgraph_hashes(g, edge_attr="k", node_attr="type", iterations=len(g))
    return np.array([h[i][-1] for i in range(len(g))])


def matched_error(pred: np.ndarray, ref: np.ndarray, record: dict) -> float:
    """Erreur absolue moyenne en cases, à permutation près des salles indiscernables."""
    sig = wl_signature(record)
    cost = np.abs(pred[:, None] - ref[None]).mean(-1)
    i, j = linear_sum_assignment(cost + 1e6 * (sig[:, None] != sig[None]))
    return float(cost[i, j].mean())


def _centered(b: np.ndarray) -> np.ndarray:
    out = np.asarray(b, dtype=np.float64).copy()
    out[:, :2] -= out[:, :2].mean(0)
    return out


def plan_distance(a: np.ndarray, b: np.ndarray, record: dict) -> float:
    """Distance entre deux plans d'un même graphe, en cases par coordonnée.

    Invariante par translation, par les 8 symétries du carré et par permutation des
    salles indiscernables : deux plans qui ne diffèrent que par ces opérations sont le
    même donjon.
    """
    a = _centered(a)
    return min(matched_error(a, _centered(augment(b, k)), record) for k in range(8))


def diversity(plans: list[np.ndarray], record: dict) -> float:
    """Distance moyenne entre les paires de plans d'un même graphe (NaN si moins de 2)."""
    d = [plan_distance(plans[i], plans[j], record)
         for i in range(len(plans)) for j in range(i + 1, len(plans))]
    return float(np.mean(d)) if d else float("nan")


class NearestTraining:
    """Distance d'un plan au plan d'entraînement le plus proche de même nombre de salles.

    Les graphes diffèrent, les salles ne se correspondent donc pas : la distance est une
    distance de Chamfer entre ensembles de boîtes centrées (moyenne L1 par coordonnée),
    minimisée sur les 8 symétries. Sert à détecter un modèle qui recopie des plans vus.
    """

    def __init__(self, train_boxes: list[np.ndarray]):
        by_n: dict[int, list[np.ndarray]] = {}
        for b in train_boxes:
            c = _centered(b)
            by_n.setdefault(len(b), []).extend(augment(c, k) for k in range(8))
        self.sets = {n: torch.tensor(np.stack(v), dtype=torch.float32) for n, v in by_n.items()}

    def sizes(self) -> set[int]:
        return set(self.sets)

    def __call__(self, b: np.ndarray) -> float:
        t = self.sets.get(len(b))
        if t is None:
            return float("nan")
        p = torch.tensor(_centered(b), dtype=torch.float32)
        best = float("inf")
        for chunk in t.split(4096):
            d = torch.cdist(p.expand(len(chunk), -1, -1), chunk, p=1) / 4
            ch = (d.min(2).values.mean(1) + d.min(1).values.mean(1)) / 2
            best = min(best, float(ch.min()))
        return best
