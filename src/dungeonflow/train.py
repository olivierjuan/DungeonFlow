"""Entraînement, suivi dans TensorBoard (`uv run tensorboard --logdir runs`)."""
import argparse
import itertools
import pathlib
import time

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .data import Dungeons, SizeBatches, boxes, collate, denormalize, load, split_by_graph
from .flow import loss_fn, sample
from .metrics import mean_gap, overlap_ratio
from .model import VelocityField
from .overfit import draw

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def to(batch, dev):
    return {k: v.to(dev) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, val_batches, shown, shown_batch, writer, step, dev) -> dict[str, float]:
    model.eval()
    # Bruit et temps figés : la courbe de validation ne bouge que si le modèle change.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        val = float(np.mean([loss_fn(model, to(b, dev)).item() for b in val_batches]))
        out = denormalize(sample(model, to(shown_batch, dev))).cpu().numpy()
    plans = [out[i, : len(r["types"])] for i, r in enumerate(shown)]
    scores = {
        "perte/validation": val,
        "plans/chevauchement": float(np.mean([overlap_ratio(b) for b in plans])),
        "plans/ecart": float(np.mean([mean_gap(b, r) for b, r in zip(plans, shown)])),
    }
    for k, v in scores.items():
        writer.add_scalar(k, v, step)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for i in range(min(4, len(shown))):
        draw(axes[0, i], boxes(shown[i]), shown[i], "Edgar")
        draw(axes[1, i], plans[i], shown[i], f"flow, pas {step}")
    fig.tight_layout()
    writer.add_figure("donjons", fig, step)
    model.train()
    return scores


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--name", default=time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=False,
                   help="calcul en demi-précision (autocast float16) ; aucun gain mesuré sur M1")
    a = p.parse_args()
    torch.manual_seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

    train, test = split_by_graph(load(a.data))
    if len(train) < a.batch:
        p.error(f"{len(train)} plans d'entraînement, moins que --batch {a.batch}")
    train_ds, test_ds = Dungeons(train), Dungeons(test, train=False)
    loader = DataLoader(train_ds, batch_sampler=SizeBatches(train_ds.sizes(), a.batch), collate_fn=collate)
    val_batches = list(DataLoader(test_ds, batch_sampler=SizeBatches(test_ds.sizes(), a.batch, False),
                                  collate_fn=collate))
    shown = list({r["graph_id"]: r for r in test}.values())[:64]
    ds = Dungeons(shown, train=False)
    shown_batch = collate([ds[i] for i in range(len(ds))])

    run = pathlib.Path("runs") / a.name
    writer = SummaryWriter(run)
    writer.add_text("config", "\n".join(f"- {k}: {v}" for k, v in vars(a).items()))
    # Références d'Edgar, en courbes plates, pour lire directement l'écart à combler.
    ref = {"chevauchement": np.mean([overlap_ratio(boxes(r)) for r in shown]),
           "ecart": np.mean([mean_gap(boxes(r), r) for r in shown])}
    print(f"{len(train)} plans d'entraînement, {len(test)} de test, sur {dev} -> {run}")

    model = VelocityField(a.dim, a.depth).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps,
        # Au moins 2 pas de montée, sinon OneCycleLR divise par zéro sur les petits essais.
        pct_start=max(0.05, 2 / a.steps))
    # La validation et l'échantillonnage restent en float32.
    scaler = torch.amp.GradScaler(dev, enabled=a.fp16)
    batches = itertools.chain.from_iterable(itertools.repeat(loader))
    t0 = time.time()
    for step, batch in enumerate(itertools.islice(batches, a.steps), 1):
        with torch.autocast(dev, torch.float16, enabled=a.fp16):
            loss = loss_fn(model, to(batch, dev))
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt), scaler.update(), sched.step()
        if step % 50 == 0:
            writer.add_scalar("perte/entrainement", loss.item(), step)
            writer.add_scalar("optim/lr", sched.get_last_lr()[0], step)
            writer.add_scalar("optim/norme_gradient", norm.item(), step)
            if a.fp16:
                writer.add_scalar("optim/echelle_fp16", scaler.get_scale(), step)
        if step % a.eval_every == 0 or step == a.steps:
            s = evaluate(model, val_batches, shown, shown_batch, writer, step, dev)
            for k, v in ref.items():
                writer.add_scalar(f"plans/{k}_edgar", v, step)
            writer.flush()
            torch.save({"model": model.state_dict(), "args": vars(a), "step": step}, run / "last.pt")
            print(f"pas {step:6d}  {time.time() - t0:5.0f}s  train {loss.item():.4f}  "
                  + "  ".join(f"{k} {v:.4f}" for k, v in s.items()), flush=True)
    writer.close()


if __name__ == "__main__":
    main()
