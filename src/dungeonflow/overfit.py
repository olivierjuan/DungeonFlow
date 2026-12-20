"""Test de surapprentissage : le modèle doit reproduire 10 donjons presque à l'identique."""
import argparse
import pathlib
import time

import matplotlib
import numpy as np
import torch

from .data import Dungeons, collate, denormalize, element_boxes, load, normalize, with_corridors
from .flow import loss_fn, sample
from .metrics import matched_error, mean_gap, overlap_ratio
from .model import VelocityField

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"entree": "#4caf50", "combat": "#90a4ae", "tresor": "#ffc107",
          "cle": "#29b6f6", "boss": "#e53935", "couloir": "#455a64"}


def draw(ax, b, record, title):
    for e in record["edges"]:
        p, q = b[e["a"]], b[e["b"]]
        ax.plot([p[0], q[0]], [p[1], q[1]], "r-" if e["lock"] is not None else "k-", lw=1, zorder=3)
    for (x, y, w, h), t in zip(b, record["types"]):
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=COLORS[t], ec="k", alpha=0.8))
    ax.autoscale_view(), ax.set_aspect("equal"), ax.axis("off"), ax.set_title(title, fontsize=8)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--repeat", type=int, default=16, help="bruits par donjon et par pas")
    p.add_argument("--out", default="runs/overfit.png")
    p.add_argument("--corridors", action=argparse.BooleanOptionalAction, default=False)
    a = p.parse_args()
    torch.manual_seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

    seen: dict[int, dict] = {}
    for r in load(a.data):
        if a.corridors and not r.get("corridors"):
            continue
        seen.setdefault(r["graph_id"], r)  # un seul plan par graphe : cible unique
    recs = list(seen.values())[: a.count]
    ds = Dungeons(recs, train=False, corridors=a.corridors)
    one = {k: v.to(dev) for k, v in collate([ds[i] for i in range(len(ds))]).items()}
    batch = {k: v.repeat_interleave(a.repeat, 0) for k, v in one.items()}

    model = VelocityField(corridors=a.corridors).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps,
        # Au moins 2 pas de montée, sinon OneCycleLR divise par zéro sur les petits essais.
        pct_start=max(0.05, 2 / a.steps))
    t0 = time.time()
    for s in range(a.steps):
        loss = loss_fn(model, batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(), sched.step()
        if s % 500 == 0 or s == a.steps - 1:
            print(f"pas {s:5d}  perte {loss.item():.4f}  {time.time() - t0:.0f}s", flush=True)

    model.eval()
    out = denormalize(sample(model, one)).cpu().numpy()
    fig, axes = plt.subplots(2, len(recs), figsize=(2.4 * len(recs), 5), squeeze=False)
    errs = []
    print("donjon éléments  erreur(cases)  chevauch. réf/généré  écart réf/généré")
    for i, r in enumerate(recs):
        el = with_corridors(r) if a.corridors else r  # erreur sur tous les éléments, couloirs compris
        ref = denormalize(torch.from_numpy(normalize(element_boxes(r, a.corridors)))).numpy()
        b, n = out[i, : len(el["types"])], len(r["types"])
        errs.append(matched_error(b, ref, el))
        print(f"{i:6d} {len(b):8d} {errs[-1]:14.2f} {overlap_ratio(ref[:n]):11.3f}/{overlap_ratio(b[:n]):.3f}"
              f" {mean_gap(ref[:n], r):12.2f}/{mean_gap(b[:n], r):.2f}")
        draw(axes[0, i], ref, el, f"Edgar {i}"), draw(axes[1, i], b, el, f"flow ({errs[-1]:.2f})")
    print(f"erreur moyenne {np.mean(errs):.3f} case(s), max {np.max(errs):.3f}")
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(), fig.savefig(a.out, dpi=110)


if __name__ == "__main__":
    main()
