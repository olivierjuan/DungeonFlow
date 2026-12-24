"""Garde les meilleurs plans générés pour chaque graphe (étape B2, réentraînement filtré).

Les plans viennent de `sample_plans`. On les classe, pour chaque graphe, par
(valide avec couloirs recalculés, part d'arêtes réalisables, −chevauchement), et on
garde les `keep` premiers. Ils sont écrits accrochés à la grille, au format des plans
d'Edgar, pour servir directement de données à `train.py`.

Usage : python -m dungeonflow.filter_plans echantillons.jsonl gardes.jsonl --keep 2
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from .data import boxes
from .metrics import corridor_boxes, overlap_ratio, realizable_edges, snap, validity


def score(r: dict) -> tuple[bool, float, float]:
    b = boxes(r)
    s = snap(b)
    return validity(s, r)[0], realizable_edges(s, r), -overlap_ratio(b)


def _corner(s: np.ndarray) -> list[dict]:
    return [{"x": int(x), "y": int(y), "w": int(w), "h": int(h)} for x, y, w, h in s]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("samples")
    p.add_argument("out")
    p.add_argument("--keep", type=int, default=2, help="plans gardés par graphe")
    p.add_argument("--min-edges", type=float, default=0.0,
                   help="part minimale d'arêtes réalisables pour garder un plan")
    a = p.parse_args()

    by_graph = defaultdict(list)
    with open(a.samples) as f:
        for r in map(json.loads, f):
            by_graph[r["graph_id"]].append(r)

    stats = defaultdict(lambda: defaultdict(list))
    with open(a.out, "w") as f:
        for plans in by_graph.values():
            scored = sorted(((score(r), r) for r in plans), key=lambda x: x[0], reverse=True)
            n = len(plans[0]["types"])
            st = stats[n]
            st["valides"].append(np.mean([s[0] for s, _ in scored]))
            for sc, r in scored[: a.keep]:
                if sc[1] < a.min_edges:
                    continue
                st["gardes_valides"].append(sc[0])
                st["gardes_aretes"].append(sc[1])
                rec = dict(r)
                rec["rooms"] = _corner(snap(boxes(r)))
                c = corridor_boxes(r)
                rec["corridors"] = _corner(c) if c is not None else None
                f.write(json.dumps(rec) + "\n")
    for n in sorted(stats):
        st = stats[n]
        print(f"{n:4d} salles : {len(st['valides'])} graphes, valides parmi les générés "
              f"{np.mean(st['valides']):.1%}, gardés {len(st['gardes_valides'])} "
              f"(valides {np.mean(st['gardes_valides'] or [0]):.1%}, "
              f"arêtes OK {np.mean(st['gardes_aretes'] or [0]):.1%})")


if __name__ == "__main__":
    main()
