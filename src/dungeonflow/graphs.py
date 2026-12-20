"""Grammaire de graphes de mission.

Invariants préservés par chaque règle : graphe simple, connexe, planaire, degré
borné, et donjon finissable (chaque clé est accessible avant sa porte).
"""
from __future__ import annotations

import random

import networkx as nx

TYPES = ["entree", "combat", "tresor", "cle", "boss"]
MAX_DEGREE = 4


def reachable(g: nx.Graph, forbidden: tuple[int, int] | None = None) -> set[int]:
    """Salles accessibles depuis l'entrée en ramassant les clés en chemin.

    `forbidden` est une arête considérée comme infranchissable. Les clés ne sont pas
    consommées : l'ensemble accessible ne fait que croître, un point fixe suffit.
    """
    start = next(n for n, d in g.nodes(data=True) if d["type"] == "entree")
    blocked = frozenset(forbidden) if forbidden else None
    seen = {start}
    while True:
        new = {
            v
            for u in seen
            for v in g[u]
            if v not in seen
            and frozenset((u, v)) != blocked
            and (g[u][v]["lock"] is None or g[u][v]["lock"] in seen)
        }
        if not new:
            return seen
        seen |= new


def is_playable(g: nx.Graph) -> bool:
    return len(reachable(g)) == len(g)


def _add(g: nx.Graph, kind: str) -> int:
    n = len(g)
    g.add_node(n, type=kind)
    return n


def _free(g: nx.Graph, nodes) -> list[int]:
    return [n for n in nodes if g.degree(n) < MAX_DEGREE and g.nodes[n]["type"] == "combat"]


def rule_extend(g: nx.Graph, rng: random.Random) -> bool:
    """a-b devient a-x-b."""
    a, b = rng.choice(list(g.edges))
    x = _add(g, "combat")
    g.remove_edge(a, b)
    g.add_edge(a, x, lock=None)
    g.add_edge(x, b, lock=None)
    return True


def rule_branch(g: nx.Graph, rng: random.Random) -> bool:
    """Ajoute un cul-de-sac : trésor ou combat."""
    free = _free(g, g)
    if not free:
        return False
    a = rng.choice(free)
    g.add_edge(a, _add(g, rng.choice(["tresor", "combat"])), lock=None)
    return True


def rule_loop(g: nx.Graph, rng: random.Random) -> bool:
    """Double une arête a-b par un chemin parallèle a-x-y-b."""
    ok = [(a, b) for a, b in g.edges if len(_free(g, (a, b))) == 2]
    if not ok:
        return False
    a, b = rng.choice(ok)
    x, y = _add(g, "combat"), _add(g, "combat")
    g.add_edges_from([(a, x), (x, y), (y, b)], lock=None)
    return True


def rule_lock(g: nx.Graph, rng: random.Random) -> bool:
    """Verrouille un pont et pose sa clé dans la zone accessible sans l'ouvrir."""
    bridges = [e for e in nx.bridges(g) if g.edges[e]["lock"] is None]
    rng.shuffle(bridges)
    for e in bridges:
        free = _free(g, sorted(reachable(g, forbidden=e)))
        if free:
            k = _add(g, "cle")
            g.add_edge(rng.choice(free), k, lock=None)
            g.edges[e]["lock"] = k
            return True
    return False


def _attempt(rng: random.Random, n_rooms: int, n_loops: int, n_locks: int) -> nx.Graph | None:
    g = nx.Graph()
    _add(g, "entree"), _add(g, "boss")
    g.add_edge(0, 1, lock=None)
    rule_extend(g, rng), rule_extend(g, rng)
    loops_left, target = n_loops, n_rooms - n_locks
    while len(g) < target:
        forced = target - len(g) <= 2 * loops_left + 1
        if loops_left and (forced or rng.random() < 0.3):
            if rule_loop(g, rng):
                loops_left -= 1
                continue
            if forced:
                return None
        if rng.random() < 0.45 and rule_branch(g, rng):
            continue
        rule_extend(g, rng)
    # Les verrous viennent en dernier : aucune boucle ne peut ensuite les contourner.
    return g if all(rule_lock(g, rng) for _ in range(n_locks)) else None


def generate(seed: int, n_rooms: int, n_loops: int = 1, n_locks: int = 1) -> nx.Graph:
    """Produit un graphe d'exactement `n_rooms` salles, déterministe par seed.

    Un tirage qui se bloque (plus de place pour une boucle ou une clé) est relancé.
    """
    if n_rooms < 4 + 2 * n_loops + n_locks:
        raise ValueError("n_rooms trop petit pour ce nombre de boucles et de verrous")
    rng = random.Random(seed)
    for _ in range(1000):
        if (g := _attempt(rng, n_rooms, n_loops, n_locks)) is not None:
            return g
    raise RuntimeError(f"aucun graphe trouvé pour seed={seed}")


def to_record(g: nx.Graph, graph_id: int, seed: int) -> dict:
    return {
        "graph_id": graph_id,
        "seed": seed,
        "types": [g.nodes[n]["type"] for n in range(len(g))],
        "edges": [{"a": a, "b": b, "lock": d["lock"]} for a, b, d in g.edges(data=True)],
    }


def from_record(r: dict) -> nx.Graph:
    g = nx.Graph()
    for i, t in enumerate(r["types"]):
        g.add_node(i, type=t)
    for e in r["edges"]:
        g.add_edge(e["a"], e["b"], lock=e["lock"])
    return g
