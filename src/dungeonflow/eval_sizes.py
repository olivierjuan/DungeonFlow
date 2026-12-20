"""Qualité des plans selon le nombre de salles : modèle contre Edgar, mêmes graphes.

Remplacé par `dungeonflow.evaluate` (protocole figé) ; conservé pour reproduire les
résultats préliminaires de `paper/resultats_preliminaires.md`.

Usage : python -m dungeonflow.eval_sizes runs/v0/last.pt graphes.jsonl [plans_edgar.jsonl]
"""
import argparse
import json
from collections import defaultdict

import numpy as np
import torch

from .data import Dungeons, boxes, collate, denormalize
from .flow import sample
from .metrics import mean_gap, overlap_ratio
from .model import VelocityField

OK = 0.01  # un plan est « propre » si moins de 1 % de sa surface se chevauche


def summary(plans: list[tuple[np.ndarray, dict]]) -> str:
    ov = np.array([overlap_ratio(b) for b, _ in plans])
    gap = np.array([mean_gap(b, r) for b, r in plans])
    return f"{ov.mean():7.3f} {np.mean(ov < OK):7.0%} {gap.mean():7.2f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("graphs")
    p.add_argument("edgar", nargs="?")
    p.add_argument("--samples", type=int, default=4, help="plans générés par graphe")
    a = p.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.checkpoint, map_location=dev)
    model = VelocityField(ck["args"]["dim"], ck["args"]["depth"]).to(dev).eval()
    model.load_state_dict(ck["model"])

    by_size = defaultdict(list)
    with open(a.graphs) as f:
        for r in map(json.loads, f):
            r["rooms"] = [{"x": 0, "y": 0, "w": 8, "h": 8}] * len(r["types"])  # factice : seul le graphe sert
            by_size[len(r["types"])].append(r)
    edgar = defaultdict(list)
    if a.edgar:
        with open(a.edgar) as f:
            for r in map(json.loads, f):
                edgar[len(r["types"])].append(r)

    torch.manual_seed(0)
    print("salles | modèle : chevauch.  propres  écart | Edgar : réussite  chevauch.  propres  écart")
    for n, recs in sorted(by_size.items()):
        ds = Dungeons(recs * a.samples, train=False)
        out = denormalize(sample(model, {k: v.to(dev) for k, v in collate([ds[i] for i in range(len(ds))]).items()}))
        plans = [(out[i, :n].cpu().numpy(), r) for i, r in enumerate(recs * a.samples)]
        line = f"{n:6d} |        {summary(plans)}"
        if edgar[n]:
            ok = [(boxes(r), r) for r in edgar[n] if r["rooms"]]
            line += f" |         {len(ok) / len(edgar[n]):5.0%}   " + (summary(ok) if ok else "")
        print(line, flush=True)


if __name__ == "__main__":
    main()
