"""Évaluation unique de toutes les méthodes sur le jeu de test figé.

Lit un ou plusieurs fichiers de plans (format d'Edgar : une ligne par plan, champs
`graph_id`, `rooms`, `corridors`, `source`, `sample`, `seconds`, `error`) et affiche un
tableau par méthode, une ligne par taille. Les plans d'Edgar donnent une méthode par
budget de temps (`edgar@10s`, `edgar@60s`). Un modèle qui génère ses couloirs donne
aussi une vue « couloirs recalculés », où seules ses salles comptent.

Usage :
  python -m dungeonflow.evaluate protocol/edgar_60s.jsonl runs/v0/plans_test.jsonl \
      --train data/plans_v0.jsonl --out runs/v0/eval.json

Définitions (détaillées dans protocol/README.md) :
- produit : le générateur a rendu un plan dans son budget ;
- valide : après accrochage à la grille, `metrics.validity` (un plan non produit est invalide) ;
- pass@k : probabilité qu'au moins un des k plans d'un graphe soit valide, estimateur
  sans biais, moyenne sur les graphes ;
- sans chevauch., arêtes OK : mesures graduées après accrochage, sur les plans produits :
  part des plans sans aucun chevauchement, part des arêtes réalisables par une porte ou
  un couloir droit (`metrics.realizable_edges`) ;
- chevauch., écart : mesures continues, avant accrochage, sur les plans produits ;
- diversité : distance moyenne entre plans d'un même graphe (`metrics.plan_distance`) ;
- nouveauté : distance au plan d'entraînement le plus proche de même taille, si `--train`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict

import numpy as np

from . import protocol
from .data import boxes
from .metrics import (NearestTraining, corridor_boxes, diversity, mean_gap, overlap_free, overlap_ratio,
                      pass_at_k, realizable_edges, snap, validity)


def load_test(path: str) -> dict[int, dict]:
    if path == str(protocol.TEST_GRAPHS) and protocol.sha256(protocol.TEST_GRAPHS) != protocol.TEST_GRAPHS_SHA256:
        sys.exit("protocol/test_graphs.jsonl a changé : son SHA-256 ne correspond plus au protocole")
    with open(path) as f:
        return {r["graph_id"]: r for r in map(json.loads, f)}


def methods(paths: list[str]) -> dict[str, list[tuple[dict, bool]]]:
    """Méthode → [(plan, produit dans le budget)]."""
    out = defaultdict(list)
    for path in paths:
        with open(path) as f:
            for r in map(json.loads, f):
                done = r["rooms"] is not None and r.get("error") is None
                if r["source"] == "edgar":
                    for b in protocol.EDGAR_BUDGETS_S:
                        out[f"edgar@{b}s"].append((r, done and r["seconds"] <= b))
                else:
                    out[r["source"]].append((r, done))
                    if r.get("corridors"):
                        # Même plan, couloirs générés ignorés : seules les salles comptent.
                        out[r["source"] + " (couloirs recalculés)"].append(({**r, "corridors": None}, done))
    return out


def _mean(v) -> float:
    v = [x for x in v if not math.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def evaluate(plans: list[tuple[dict, bool]], test: dict[int, dict], nearest: NearestTraining | None) -> dict:
    by_graph = defaultdict(list)
    for r, done in plans:
        g = test.get(r["graph_id"])
        if g is None or g["types"] != r["types"] or g["edges"] != r["edges"]:
            sys.exit(f"plan pour un graphe absent du jeu de test : graph_id={r['graph_id']}")
        by_graph[r["graph_id"]].append((r, done))

    rows = {}
    for n in protocol.TEST_SIZES:
        gids = [i for i, g in test.items() if len(g["types"]) == n]
        if not any(i in by_graph for i in gids):
            continue
        missing = [i for i in gids if i not in by_graph]
        if missing:
            sys.exit(f"{len(missing)} graphes de {n} salles sans plan : évaluation partielle refusée")
        valid, produced, ov, gap, div, nov, secs, counts, reasons = [], [], [], [], [], [], [], [], Counter()
        free, edges_ok = [], []
        per_graph_valid = []
        for i in gids:
            ps = sorted(by_graph[i], key=lambda x: x[0]["sample"])
            c = 0
            made = []
            for r, done in ps:
                produced.append(done)
                if not done:
                    valid.append(False)
                    reasons["non produit"] += 1
                    continue
                b = boxes(r)
                made.append(b)
                s = snap(b)
                ok, why = validity(s, r, corridor_boxes(r))
                free.append(overlap_free(s))
                edges_ok.append(realizable_edges(s, r))
                valid.append(ok)
                c += ok
                reasons[why or "valide"] += 1
                ov.append(overlap_ratio(b))
                gap.append(mean_gap(b, r))
                secs.append(r["seconds"])
                if nearest is not None:
                    nov.append(nearest(b))
            counts.append(len(ps))
            per_graph_valid.append((len(ps), c))
            div.append(diversity(made[: protocol.DIVERSITY_SAMPLES], test[i]))
        rows[n] = {
            "graphs": len(gids),
            "plans_per_graph": int(min(counts)),
            "produced": float(np.mean(produced)),
            "valid": float(np.mean(valid)),
            **{f"pass@{k}": _mean([pass_at_k(m, c, k) for m, c in per_graph_valid]) for k in protocol.PASS_K},
            "overlap_free": _mean(free),
            "realizable_edges": _mean(edges_ok),
            "overlap": _mean(ov),
            "gap": _mean(gap),
            "diversity": _mean(div),
            "novelty": _mean(nov),
            "median_seconds": float(np.median(secs)) if secs else float("nan"),
            "reasons": dict(reasons),
        }
    return rows


def _fmt(v, kind: str) -> str:
    if isinstance(v, float) and math.isnan(v):
        return "–"
    return {"pct": f"{v:.0%}", "f3": f"{v:.3f}", "f2": f"{v:.2f}", "s": f"{v:.3g} s"}.get(kind, str(v))


COLUMNS = ([("graphs", "graphes", ""), ("plans_per_graph", "plans/graphe", ""), ("produced", "produits", "pct"),
            ("valid", "valides", "pct")]
           + [(f"pass@{k}", f"pass@{k}", "pct") for k in protocol.PASS_K]
           + [("overlap_free", "sans chevauch.", "pct"), ("realizable_edges", "arêtes OK", "pct"),
              ("overlap", "chevauch.", "f3"), ("gap", "écart", "f2"), ("diversity", "diversité", "f2"),
              ("novelty", "nouveauté", "f2"), ("median_seconds", "temps médian", "s")])


def table(name: str, rows: dict) -> str:
    head = "| salles | " + " | ".join(c[1] for c in COLUMNS) + " |"
    lines = [f"### {name}", "", head, "|" + "---|" * (len(COLUMNS) + 1)]
    for n, row in rows.items():
        marker = "" if n <= protocol.TRAIN_MAX_ROOMS else " *"
        lines.append(f"| {n}{marker} | " + " | ".join(_fmt(row[k], f) for k, _, f in COLUMNS) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("plans", nargs="+")
    p.add_argument("--graphs", default=str(protocol.TEST_GRAPHS))
    p.add_argument("--train", help="plans d'entraînement, pour la nouveauté")
    p.add_argument("--out", help="résultats complets en JSON")
    a = p.parse_args()
    test = load_test(a.graphs)
    nearest = None
    if a.train:
        with open(a.train) as f:
            nearest = NearestTraining([boxes(r) for r in map(json.loads, f) if r["rooms"]])
    results = {}
    print(f"Protocole v{protocol.VERSION}. * : au-delà des tailles d'entraînement "
          f"({protocol.TRAIN_MAX_ROOMS} salles).\n")
    for name, plans in sorted(methods(a.plans).items()):
        results[name] = evaluate(plans, test, nearest)
        print(table(name, results[name]) + "\n", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"protocol": protocol.VERSION, "plans": a.plans, "train": a.train, "results": results}, f,
                      indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
