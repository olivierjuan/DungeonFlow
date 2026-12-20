"""Planche de plans générés par le modèle à plusieurs tailles, chevauchements en rouge.

Usage : python -m dungeonflow.plot_sizes runs/v0/last.pt graphes.jsonl sortie.png
"""
import argparse
import json
from collections import defaultdict

import matplotlib
import torch

from .data import Dungeons, collate, denormalize
from .flow import sample
from .metrics import mean_gap, overlap_ratio
from .model import VelocityField
from .overfit import draw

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
    a = p.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ck = torch.load(a.checkpoint, map_location=dev)
    model = VelocityField(ck["args"]["dim"], ck["args"]["depth"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    by_size = defaultdict(list)
    with open(a.graphs) as f:
        for r in map(json.loads, f):
            r["rooms"] = [{"x": 0, "y": 0, "w": 8, "h": 8}] * len(r["types"])
            by_size[len(r["types"])].append(r)

    torch.manual_seed(0)
    fig, axes = plt.subplots(a.per_size, len(a.sizes), figsize=(4.6 * len(a.sizes), 4.6 * a.per_size), squeeze=False)
    for c, n in enumerate(a.sizes):
        recs = by_size[n][: a.per_size]
        ds = Dungeons(recs, train=False)
        out = denormalize(sample(model, {k: v.to(dev) for k, v in collate([ds[i] for i in range(len(ds))]).items()}))
        for r_i, rec in enumerate(recs):
            b = out[r_i, :n].cpu().numpy()
            ax = axes[r_i, c]
            draw(ax, b, rec, f"{n} salles — chevauchement {overlap_ratio(b):.1%}, écart {mean_gap(b, rec):.1f}")
            overlaps(ax, b)
            ax.title.set_fontsize(10)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="k") for c in
               ["#4caf50", "#90a4ae", "#ffc107", "#29b6f6", "#e53935", "#ff1744"]]
    fig.legend(handles, ["entrée", "combat", "trésor", "clé", "boss", "chevauchement"], loc="lower center",
               ncol=6, fontsize=12, frameon=False)
    fig.suptitle("DungeonFlow v0 — plans bruts générés (entraîné jusqu'à 40 salles)", fontsize=15)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(a.out, dpi=90)


if __name__ == "__main__":
    main()
