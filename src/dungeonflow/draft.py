"""Affinage dérivable de l'échantillonneur, à la DRaFT-K (étape B3).

On génère des plans avec le modèle affiné, en Euler de 0 à 1. Les `k` derniers pas
gardent le graphe de calcul, les précédents non. On rétropropage ensuite la récompense
dérivable, ici −`flow.energy` par élément, à travers ces k pas jusqu'aux poids.

Une pénalité garde le modèle près du modèle de départ : l'écart quadratique moyen entre
sa vitesse et celle du modèle de référence, figé, le long des k pas. Pour une EDS, ce
serait la KL entre les deux mesures de chemins, à un facteur près. Pour une EDO, c'en
est l'analogue usuel.

Usage : python -m dungeonflow.draft runs/v1/last.pt data/plans_v1.jsonl --name b3
"""
import argparse
import copy
import itertools
import pathlib
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .data import LOCKED, LOCKED_C, Dungeons, SizeBatches, collate, denormalize, load, split_by_graph
from .flow import energy
from .model import center, load_checkpoint
from .train import evaluate, to


def rollout(model, ref, batch, steps: int, k: int, margin: float):
    """Échantillonne en gardant le graphe des `k` derniers pas.

    Renvoie (termes de l'énergie par élément, par plan ; écart de vitesse au modèle de
    référence).
    """
    mask = batch["mask"]
    args = (batch["types"], batch["rel"], mask)
    m = mask[..., None].float()
    x = center(torch.randn(*mask.shape, 4, device=mask.device), mask)
    with torch.no_grad():
        for i in range(steps - k):
            t = torch.full((len(x),), i / steps, device=x.device)
            x = x + model(t, x, *args) / steps
    drift = x.new_zeros(())
    for i in range(steps - k, steps):
        t = torch.full((len(x),), i / steps, device=x.device)
        v = model(t, x, *args)
        with torch.no_grad():
            v_ref = ref(t, x, *args)
        drift = drift + (((v - v_ref) ** 2) * m).sum() / (m.sum() * 4)
        x = x + v / steps
    locked = LOCKED_C if model.corridors else LOCKED
    b = denormalize(x)
    parts = energy(b, batch, locked, margin, parts=True)
    # Intégralité des tailles : un couloir n'est exact après accrochage que si sa longueur
    # et les côtés des salles qu'il relie sont entiers. sin²(π·s) est nul aux entiers.
    parts["integralite"] = (torch.sin(torch.pi * b[..., 2:]) ** 2).sum(-1).mul(mask).sum(1)
    return {name: v / mask.sum(1) for name, v in parts.items()}, drift / k


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", help="modèle de départ, qui sert aussi de référence pour la pénalité")
    p.add_argument("data", help="plans d'Edgar : seuls les graphes servent, plus la validation")
    p.add_argument("--name", default=time.strftime("draft-%Y%m%d-%H%M%S"))
    p.add_argument("--steps", type=int, default=2000, help="pas d'optimisation")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--k", type=int, default=10, help="pas d'Euler traversés par le gradient")
    p.add_argument("--sample-steps", type=int, default=50)
    p.add_argument("--kl", type=float, default=1.0, help="poids de la pénalité d'écart de vitesse")
    p.add_argument("--margin", type=float, default=0.25)
    p.add_argument("--w-overlap", type=float, default=1.0, help="poids du chevauchement")
    p.add_argument("--w-structure", type=float, default=10.0,
                   help="poids de l'écart et de l'alignement : sans lui, le chevauchement domine "
                        "et l'affinage sacrifie les arêtes")
    p.add_argument("--w-integer", type=float, default=0.0, help="poids de l'intégralité des tailles")
    p.add_argument("--eval-every", type=int, default=100)
    a = p.parse_args()
    torch.manual_seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

    model = load_checkpoint(a.checkpoint, dev).train()
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    c = model.corridors
    base_args = torch.load(a.checkpoint, map_location="cpu")["args"]

    train, test = split_by_graph(load(a.data))
    if c:
        train, test = ([r for r in rs if r.get("corridors")] for rs in (train, test))
    graphs = list({r["graph_id"]: r for r in train}.values())  # un plan par graphe suffit
    ds = Dungeons(graphs, train=False, corridors=c)
    loader = DataLoader(ds, batch_sampler=SizeBatches(ds.sizes(), a.batch), collate_fn=collate)
    test_ds = Dungeons(test[:2000], train=False, corridors=c)
    val_batches = list(DataLoader(test_ds, batch_sampler=SizeBatches(test_ds.sizes(), 128, False),
                                  collate_fn=collate))
    shown = list({r["graph_id"]: r for r in test}.values())[:64]
    sds = Dungeons(shown, train=False, corridors=c)
    shown_batch = collate([sds[i] for i in range(len(sds))])

    run = pathlib.Path("runs") / a.name
    writer = SummaryWriter(run)
    writer.add_text("config", "\n".join(f"- {k}: {v}" for k, v in vars(a).items()))
    print(f"{len(graphs)} graphes d'entraînement, sur {dev} -> {run}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    batches = itertools.chain.from_iterable(itertools.repeat(loader))
    t0, hist = time.time(), []
    s = evaluate(model, val_batches, shown, shown_batch, writer, 0, dev)
    print("départ  " + "  ".join(f"{k} {v:.4f}" for k, v in s.items()), flush=True)
    for step, batch in enumerate(itertools.islice(batches, a.steps), 1):
        b = to(batch, dev)
        parts, drift = rollout(model, ref, b, a.sample_steps, a.k, a.margin)
        w = {"chevauchement": a.w_overlap, "ecart": a.w_structure, "alignement": a.w_structure,
             "integralite": a.w_integer}
        e = sum(w.get(name, 1.0) * v for name, v in parts.items())
        loss = e.mean() + a.kl * drift
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        hist.append((e.mean().item(), drift.item()))
        for name, v in parts.items():
            writer.add_scalar(f"energie/{name}", v.mean().item(), step)
        if step % 10 == 0:
            em, dm = np.mean(hist[-10:], 0)
            writer.add_scalar("draft/energie_par_element", em, step)
            writer.add_scalar("draft/ecart_vitesse", dm, step)
            writer.add_scalar("optim/norme_gradient", norm.item(), step)
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            s = evaluate(model, val_batches, shown, shown_batch, writer, step, dev)
            model.train()
            writer.flush()
            torch.save({"model": model.state_dict(), "args": {**base_args, "draft": vars(a)}, "step": step},
                       run / "last.pt")
            em, dm = np.mean(hist[-a.eval_every:], 0)
            print(f"pas {step:5d}  {time.time() - t0:5.0f}s  énergie {em:.4f}  écart {dm:.5f}  "
                  + "  ".join(f"{k} {v:.4f}" for k, v in s.items()), flush=True)
    writer.close()


if __name__ == "__main__":
    main()
