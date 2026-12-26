"""Flow-GRPO : apprentissage par renforcement du champ de vitesse (étape B4).

Convention du dépôt : s = 0 bruit, s = 1 donjon, x_s = s·x₁ + (1 − s)·ε.

**EDO → EDS.** Pour cette interpolation, la vitesse apprise v(x, s) donne aussi le
score : x̂₁ = x + (1 − s)·v, ε̂ = x − s·v, et ∇log p_s(x) = −ε̂ / (1 − s). L'EDS

    dx = [v − g²/2 · (x − s·v)/(1 − s)] ds + g dw

a les mêmes marginales que l'EDO dx = v ds, quel que soit g. Comme Flow-GRPO, on prend
g² = a²·(1 − s)/s, ce qui fait diverger g en s = 0 ; on le borne au premier pas en
prenant s ≥ ds. Un pas d'Euler–Maruyama est une transition gaussienne de moyenne
x + dérive·ds et d'écart type g·√ds, indépendant des poids : le rapport des
probabilités entre deux politiques ne dépend que des moyennes.

**GRPO.** Pour chaque graphe, un groupe de G plans. L'avantage d'un plan est sa
récompense centrée et réduite dans le groupe. Objectif PPO écrêté sur le rapport des
probabilités de chaque transition ; la log-probabilité est moyennée sur les
coordonnées, comme dans Flow-GRPO, d'où un écrêtage très serré. La pénalité KL est
celle des deux gaussiennes de transition, ‖μ_θ − μ_ref‖² / (2σ²), par coordonnée.

Usage (donjons) :
  python -m dungeonflow.grpo runs/b3/last.pt --name b4 --sizes 40 50 60 80 100
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import pathlib
import random
import time
from multiprocessing import Pool

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from .data import collate, denormalize, graph_inputs
from .graphs import generate, to_record
from .metrics import _overlaps, diversity, overlap_free, overlap_ratio, realizable_edges, snap, validity
from .model import center, load_checkpoint
from .protocol import DEV_SEED_START


# --- Cœur générique : EDS, log-probabilité, avantages ----------------------------

def sde_step(v: torch.Tensor, x: torch.Tensor, s: float, ds: float, a: float,
             mask: torch.Tensor | None = None, noise: torch.Tensor | None = None):
    """Un pas d'Euler–Maruyama de l'EDS de mêmes marginales que dx = v ds.

    Renvoie (x suivant, moyenne, écart type). `mask` (B, n) : éléments réels ; le bruit
    est alors centré sur eux, comme le bruit initial, pour garder l'invariance par
    translation. Avec a = 0, c'est exactement le pas d'Euler de l'EDO.
    """
    g2 = a * a * (1 - s) / max(s, ds)
    drift = v - g2 / 2 * (x - s * v) / (1 - s)
    mean = x + drift * ds
    std = math.sqrt(g2 * ds)
    if noise is None:
        noise = torch.randn_like(x)
    if mask is not None:
        noise = center(noise, mask) * mask[..., None]
    return mean + std * noise, mean, std


def log_prob(x_next: torch.Tensor, mean: torch.Tensor, std: float,
             mask: torch.Tensor | None = None) -> torch.Tensor:
    """Log-densité de la transition, à une constante près, moyennée par coordonnée : (B,)."""
    lp = -((x_next - mean) ** 2) / (2 * std * std)
    if mask is None:
        return lp.flatten(1).mean(1)
    m = mask[..., None].expand_as(lp)
    return (lp * m).flatten(1).sum(1) / m.flatten(1).sum(1)


def group_advantages(r: torch.Tensor, group: int, eps: float = 1e-4) -> torch.Tensor:
    """Récompenses (K·G,), groupes contigus de taille G → avantages centrés réduits."""
    g = r.view(-1, group)
    return ((g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + eps)).flatten()


def grpo_loss(logp_new, logp_old, adv, clip: float):
    """Objectif PPO écrêté, à minimiser ; renvoie aussi la part de transitions écrêtées."""
    ratio = torch.exp(logp_new - logp_old)
    unclipped = ratio * adv
    clipped = ratio.clamp(1 - clip, 1 + clip) * adv
    loss = -torch.minimum(unclipped, clipped).mean()
    frac = ((ratio - 1).abs() > clip).float().mean()
    return loss, frac


def rollout(vel, x: torch.Tensor, steps: int, a: float, mask=None):
    """Échantillonne par l'EDS sans gradient ; garde la trajectoire et les log-probabilités.

    `vel(s, x)` donne la vitesse. Renvoie (trajectoire (T+1, …), log p (T, B)).
    """
    xs, lps = [x], []
    ds = 1 / steps
    with torch.no_grad():
        for i in range(steps):
            s = i * ds
            x, mean, std = sde_step(vel(s, x), x, s, ds, a, mask)
            xs.append(x)
            lps.append(log_prob(x, mean, std, mask))
    return torch.stack(xs), torch.stack(lps)


def update(vel, vel_ref, opt, xs, lps_old, adv, steps: int, a: float, clip: float, beta: float,
           chunks: int, mask=None, params=None, train_steps: int | None = None,
           max_s: float = 1.0) -> dict[str, float]:
    """Une passe d'optimisation sur les transitions d'une génération.

    Les pas de temps sont mélangés, réduits à `train_steps` tirés au hasard s'il est
    donné (pour le coût, comme dans Flow-GRPO), et répartis en `chunks` lots ; un pas
    d'optimiseur par lot. Seuls les pas où s < `max_s` sont entraînés : le gradient d'une
    transition par rapport à la vitesse est proportionnel à ξ·√ds / g, qui explose en fin
    de trajectoire où g → 0, alors que le bruit y est minuscule et presque sans lien avec
    la récompense. Dès le deuxième lot, la politique diffère de celle qui a généré : c'est là que le
    rapport et l'écrêtage agissent.
    """
    ds = 1 / steps
    allowed = [i for i in range(steps) if i / steps < max_s]
    order = random.sample(allowed, min(train_steps or steps, len(allowed)))
    n = len(order)
    stats = {"perte": 0.0, "kl": 0.0, "ecretees": 0.0}
    for chunk in np.array_split(order, chunks):
        opt.zero_grad()
        for i in chunk:
            s = i * ds
            x, x_next = xs[i], xs[i + 1]
            _, mean, std = sde_step(vel(s, x), x, s, ds, a, mask, noise=torch.zeros_like(x))
            with torch.no_grad():
                _, mean_ref, _ = sde_step(vel_ref(s, x), x, s, ds, a, mask, noise=torch.zeros_like(x))
            lp = log_prob(x_next, mean, std, mask)
            loss, frac = grpo_loss(lp, lps_old[i], adv, clip)
            d = (mean - mean_ref) ** 2 / (2 * std * std)
            if mask is not None:
                m = mask[..., None].expand_as(d)
                kl = (d * m).sum() / m.sum()
            else:
                kl = d.mean()
            ((loss + beta * kl) / len(chunk)).backward()
            stats["perte"] += loss.item() / n
            stats["kl"] += kl.item() / n
            stats["ecretees"] += frac.item() / n
        if params is not None:
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            stats["norme_gradient"] = stats.get("norme_gradient", 0.0) + norm.item() / chunks
        opt.step()
    return stats


# --- Donjons ----------------------------------------------------------------------

def free_fraction(s: np.ndarray) -> float:
    """Part des salles accrochées qui ne chevauchent aucune autre salle.

    Version graduée de `overlap_free` : elle varie encore aux grandes tailles, où presque
    aucun plan n'est entièrement sans chevauchement et où le terme binaire vaut toujours 0.
    """
    n = len(s)
    hit = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        o = _overlaps(s[i], s[i + 1:])
        if o.any():
            hit[i] = True
            hit[i + 1:][o] = True
    return float(1 - hit.mean())


def _reward_terms(args) -> tuple[float, float, float, float, float]:
    """(valide, arêtes réalisables, chevauchement, sans chevauchement, part de salles
    sans chevauchement) d'un plan."""
    b, rec = args
    n = len(rec["types"])
    rooms = b[:n].astype(np.float64)
    s = snap(rooms)
    return (float(validity(s, rec)[0]), realizable_edges(s, rec), overlap_ratio(rooms),
            float(overlap_free(s)), free_fraction(s))


def make_pool(size: int, count: int, seed: int) -> list[dict]:
    """Graphes de `size` salles, seeds dédiées à B4 (sous celles du jeu de développement)."""
    out = []
    for i in range(count):
        sd = seed + i
        rng = random.Random(f"params-{sd}")
        g = generate(sd, size, rng.randint(0, max(1, size // 10)), rng.randint(0, 2))
        out.append({**to_record(g, sd, sd), "graph_id": sd})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", help="modèle de départ, aussi référence de la KL")
    p.add_argument("--name", default=time.strftime("grpo-%Y%m%d-%H%M%S"))
    p.add_argument("--sizes", type=int, nargs="+", default=[40, 50, 60, 80, 100],
                   help="apprentissage progressif : une étape par taille")
    p.add_argument("--iters", type=int, default=150, help="itérations par taille")
    p.add_argument("--graphs", type=int, default=8, help="graphes par itération")
    p.add_argument("--group", type=int, default=8, help="plans par graphe")
    p.add_argument("--steps", type=int, default=50,
                   help="pas de l'EDS ; à 20 pas, les plans du modèle DRaFT se dégradent nettement")
    p.add_argument("--train-steps", type=int, default=10, help="pas de temps tirés pour la mise à jour")
    p.add_argument("--max-s", type=float, default=0.8, help="pas entraînés : s < max_s")
    p.add_argument("--a", type=float, default=0.3,
                   help="niveau de bruit de l'EDS ; 0,7 dégrade les plans à 50 pas (arêtes 96 → 91 %%)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.01, help="poids de la KL")
    p.add_argument("--clip", type=float, default=1e-3)
    p.add_argument("--chunks", type=int, default=2)
    p.add_argument("--w-valid", type=float, default=1.0)
    p.add_argument("--w-edges", type=float, default=1.0)
    p.add_argument("--w-overlap", type=float, default=10.0)
    p.add_argument("--w-free", type=float, default=0.5)
    p.add_argument("--w-free-frac", type=float, default=0.0,
                   help="poids de la part de salles sans chevauchement (récompense graduée)")
    p.add_argument("--mix", type=int, default=0,
                   help="fenêtre de tailles : à l'étape de taille S, chaque itération tire une taille "
                        "parmi les étapes déjà vues dans [S − mix, S]")
    p.add_argument("--pool", type=int, default=2000, help="graphes générés par taille")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    torch.manual_seed(0), random.seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

    model = load_checkpoint(a.checkpoint, dev).train()
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    base_args = torch.load(a.checkpoint, map_location="cpu")["args"]
    c = model.corridors
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    run = pathlib.Path("runs") / a.name
    writer = SummaryWriter(run)
    writer.add_text("config", "\n".join(f"- {k}: {v}" for k, v in vars(a).items()))
    pool = Pool(a.workers)
    t0, it = time.time(), 0
    assert 400_000 + max(a.sizes) * 1000 + a.pool < DEV_SEED_START

    orders, inputs = {}, {}
    for size in a.sizes:
        graphs = make_pool(size, a.pool, 400_000 + size * 1000)
        inputs.update({r["graph_id"]: graph_inputs(r, c) for r in graphs})
        orders[size] = itertools.cycle(random.sample(graphs, len(graphs)))
        window = [s for s in orders if size - a.mix <= s <= size]
        for k in range(a.iters):
            it += 1
            # Une seule taille par itération : pas de padding, groupes comparables.
            order = orders[random.choice(window)]
            recs = [next(order) for _ in range(a.graphs)]
            items = [(np.zeros((len(inputs[r["graph_id"]][0]), 4), np.float32), *inputs[r["graph_id"]])
                     for r in recs for _ in range(a.group)]
            batch = {key: v.to(dev) for key, v in collate(items).items()}
            mask = batch["mask"]
            targs = (batch["types"], batch["rel"], mask)

            def vel(s, x, net=model):
                return net(torch.full((len(x),), s, device=x.device), x, *targs)

            def vel_ref(s, x):
                return vel(s, x, ref)

            x0 = center(torch.randn(*mask.shape, 4, device=dev), mask)
            model.eval()
            xs, lps = rollout(vel, x0, a.steps, a.a, mask)
            model.train()

            plans = denormalize(xs[-1]).cpu().numpy()
            terms = np.array(pool.map(_reward_terms, [(plans[j], recs[j // a.group]) for j in range(len(plans))]))
            valid, edges, ov, free, free_frac = terms.T
            reward = (a.w_valid * valid + a.w_edges * edges - a.w_overlap * ov + a.w_free * free
                      + a.w_free_frac * free_frac)
            r = torch.tensor(reward, dtype=torch.float32, device=dev)
            adv = group_advantages(r, a.group)
            st = update(vel, vel_ref, opt, xs, lps, adv, a.steps, a.a, a.clip, a.beta, a.chunks, mask,
                        list(model.parameters()), a.train_steps, a.max_s)

            logs = {"recompense": reward.mean(), "valides": valid.mean(), "aretes_ok": edges.mean(),
                    "chevauchement": ov.mean(), "sans_chevauchement": free.mean(),
                    "salles_libres": free_frac.mean(), **st,
                    "taille": len(recs[0]["types"])}
            if k % 10 == 0:
                n = len(recs[0]["types"])
                logs["diversite"] = float(np.mean([diversity([plans[g * a.group + j][:n] for j in range(a.group)],
                                                             recs[g]) for g in range(2)]))
            for key, v in logs.items():
                writer.add_scalar(f"grpo/{key}", v, it)
            if k % 10 == 0 or k == a.iters - 1:
                print(f"{size:3d} ({len(recs[0]['types']):3d}) salles  it {k:4d}  {time.time() - t0:6.0f}s  "
                      + "  ".join(f"{key} {v:.4f}" for key, v in logs.items() if key != "taille"), flush=True)
        ck = {"model": model.state_dict(), "args": {**base_args, "grpo": vars(a)}, "step": it}
        torch.save(ck, run / f"taille_{size}.pt")
        torch.save(ck, run / "last.pt")
        writer.flush()
    pool.close()
    writer.close()


if __name__ == "__main__":
    main()
