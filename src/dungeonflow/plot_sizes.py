"""Planche de plans générés par le modèle à plusieurs tailles, chevauchements en rouge.

Usage : python -m dungeonflow.plot_sizes runs/v0/last.pt graphes.jsonl sortie.png
"""
import argparse
import json
from collections import defaultdict

import matplotlib
import torch

import numpy as np

from .data import collate, denormalize, graph_inputs, with_corridors
from .flow import sample
from .metrics import mean_gap, overlap_ratio
from .model import load_checkpoint
from .overfit import COLORS, draw

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def overlaps(ax, b):
    for i in range(len(b)):
        for j in range(i + 1, len(b)):
            lo = torch.maximum(torch.tensor(b[i, :2] - b[i, 2:] / 2), torch.tensor(b[j, :2] - b[j, 2:] / 2))
            hi = torch.minimum(torch.tensor(b[i, :2] + b[i, 2:] / 2), torch.tensor(b[j, :2] + b[j, 2:] / 2))
            if (hi > lo).all():
                w, h = (hi - lo).tolist()
                ax.add_patch(plt.Rectangle(lo.tolist(), w, h, fc="#ff1744", ec="#b71c1c", lw=1.2, zorder=4))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("graphs")
    p.add_argument("out")
    p.add_argument("--sizes", type=int, nargs="+", default=[20, 40, 60, 80])
    p.add_argument("--per-size", type=int, default=3)
    p.add_argument("--title", default="DungeonFlow v0 — plans bruts générés (entraîné jusqu'à 40 salles)")
    a = p.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = load_checkpoint(a.checkpoint, dev)
    c = model.corridors
    by_size = defaultdict(list)
    with open(a.graphs) as f:
        for r in map(json.loads, f):
            by_size[len(r["types"])].append(r)

    torch.manual_seed(0)
    fig, axes = plt.subplots(a.per_size, len(a.sizes), figsize=(4.6 * len(a.sizes), 4.6 * a.per_size), squeeze=False)
    for col, n in enumerate(a.sizes):
        recs = by_size[n][: a.per_size]
        inputs = [graph_inputs(r, c) for r in recs]
        batch = collate([(np.zeros((len(t), 4), np.float32), t, rel) for t, rel in inputs])
        out = denormalize(sample(model, {k: v.to(dev) for k, v in batch.items()}))
        for r_i, rec in enumerate(recs):
            m = len(inputs[r_i][0])
            b = out[r_i, :m].cpu().numpy()
            ax = axes[r_i, col]
            draw(ax, b, with_corridors(rec) if c else rec,
                 f"{n} salles — chevauchement {overlap_ratio(b[:n]):.1%}, écart {mean_gap(b[:n], rec):.1f}")
            overlaps(ax, b[:n])
            ax.title.set_fontsize(10)
    names = {"entree": "entrée", "combat": "combat", "tresor": "trésor", "cle": "clé", "boss": "boss",
             "couloir": "couloir"}
    keys = [k for k in names if k != "couloir" or c]
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[k], ec="k") for k in keys]
    handles.append(plt.Rectangle((0, 0), 1, 1, fc="#ff1744", ec="k"))
    fig.legend(handles, [names[k] for k in keys] + ["chevauchement"], loc="lower center",
               ncol=len(handles), fontsize=12, frameon=False)
    fig.suptitle(a.title, fontsize=15)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(a.out, dpi=90)


if __name__ == "__main__":
    main()
