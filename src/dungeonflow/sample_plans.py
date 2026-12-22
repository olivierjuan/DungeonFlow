"""Génère les plans d'un modèle sur les graphes de test, au format des plans d'Edgar.

Chaque méthode (modèle de base, guidage, RL...) écrit ses plans dans ce format ;
`dungeonflow.evaluate` les compare ensuite toutes de la même façon.

Usage : python -m dungeonflow.sample_plans runs/v0/last.pt plans.jsonl [--name v0]
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import protocol
from .data import collate, denormalize, graph_inputs
from .flow import sample
from .model import load_checkpoint


def _sync(dev: str) -> None:
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--graphs", default=str(protocol.TEST_GRAPHS))
    p.add_argument("--name", help="nom de la méthode (défaut : dossier du checkpoint)")
    p.add_argument("--samples", type=int, default=protocol.MODEL_SAMPLES)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--guide", type=float, default=0.0, help="poids λ du guidage par gradient (B1)")
    p.add_argument("--power", type=float, default=1.0, help="λ(t) = guide · t^power")
    p.add_argument("--margin", type=float, default=0.0, help="marge du chevauchement (cases)")
    p.add_argument("--clip", type=float, default=0.0, help="déplacement max du guidage par pas (cases)")
    p.add_argument("--sizes", type=int, nargs="+", help="tailles à générer (défaut : toutes)")
    a = p.parse_args()
    name = "model:" + (a.name or Path(a.checkpoint).parent.name)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = load_checkpoint(a.checkpoint, dev)
    torch.manual_seed(a.seed)

    by_size = defaultdict(list)
    with open(a.graphs) as f:
        for r in map(json.loads, f):
            if not a.sizes or len(r["types"]) in a.sizes:
                by_size[len(r["types"])].append(r)

    with open(a.out, "w") as f:
        for n, recs in sorted(by_size.items()):
            jobs = [(r, k) for k in range(a.samples) for r in recs]
            cache = {r["graph_id"]: graph_inputs(r, model.corridors) for r in recs}
            start = time.perf_counter()
            for i in range(0, len(jobs), a.batch):
                chunk = jobs[i : i + a.batch]
                batch = collate([(np.zeros((len(cache[r["graph_id"]][0]), 4), np.float32), *cache[r["graph_id"]])
                                 for r, _ in chunk])
                t0 = time.perf_counter()
                out = denormalize(sample(model, {k: v.to(dev) for k, v in batch.items()}, a.steps, a.guide, a.power, a.margin, a.clip))
                _sync(dev)
                per_plan = (time.perf_counter() - t0) / len(chunk)
                for (r, k), b in zip(chunk, out.cpu().numpy()):
                    rec = {key: r[key] for key in ("graph_id", "seed", "types", "edges")}
                    # Même format qu'Edgar : coin bas-gauche, en flottants (accrochage à l'évaluation).
                    corner = [{"x": float(cx - w / 2), "y": float(cy - h / 2), "w": float(w), "h": float(h)}
                              for cx, cy, w, h in b[: n + len(r["edges"])]]
                    rec["rooms"] = corner[:n]
                    rec["corridors"] = corner[n:] if model.corridors else None
                    rec |= {"source": name, "sample": k, "seconds": per_plan,
                            "error": None, "steps": a.steps, "sample_seed": a.seed,
                            "guide": a.guide, "power": a.power, "margin": a.margin, "clip": a.clip}
                    f.write(json.dumps(rec) + "\n")
            print(f"{n:4d} salles : {len(jobs)} plans en {time.perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
