"""Flow-GRPO sur un problème jouet en 2D, où l'effet attendu est connu (étape B4).

Données : 8 gaussiennes (écart type 0,1) sur un cercle de rayon 2. Un flow est d'abord
entraîné par flow matching. Récompense **non dérivable** : 1 si le point est plus proche
de l'un des modes 0, 1 ou 2 que des autres, et à moins de 3 écarts types de lui ; 0
sinon.

Attendu : la masse passe de 3/8 à presque 1 sur les modes récompensés, et les points
restent sur des modes. S'ils glissaient entre les modes, ce serait un contournement de
la récompense. La KL retient le modèle près de sa distribution de départ.

Usage : python -m dungeonflow.grpo_toy paper/figures/grpo_jouet.png
"""
import argparse
import copy
import math

import matplotlib
import numpy as np
import torch
import torch.nn as nn

from .grpo import group_advantages, rollout, update

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CENTERS = torch.tensor([[2 * math.cos(2 * math.pi * k / 8), 2 * math.sin(2 * math.pi * k / 8)] for k in range(8)])
STD, REWARDED = 0.1, (0, 1, 2)


class MLP(nn.Module):
    def __init__(self, dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 + 16, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU(),
                                 nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 2))

    def forward(self, s: float, x: torch.Tensor) -> torch.Tensor:
        f = torch.arange(8, dtype=x.dtype) * math.pi
        t = torch.full((len(x), 1), float(s)) if not torch.is_tensor(s) else s[:, None]
        return self.net(torch.cat([x, torch.sin(f * t), torch.cos(f * t)], 1))


def data(n: int) -> torch.Tensor:
    return CENTERS[torch.randint(0, 8, (n,))] + STD * torch.randn(n, 2)


def modes(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Indice du mode le plus proche, et vrai si le point est à moins de 3 écarts types."""
    d = torch.cdist(x, CENTERS)
    dist, k = d.min(1)
    return k, dist < 3 * STD


def reward(x: torch.Tensor) -> torch.Tensor:
    k, on = modes(x)
    return (torch.isin(k, torch.tensor(REWARDED)) & on).float()


def pretrain(model: MLP, steps: int = 6000) -> None:
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(steps):
        x1 = data(512)
        x0 = torch.randn_like(x1)
        s = torch.rand(512)
        xs = s[:, None] * x1 + (1 - s[:, None]) * x0
        loss = ((model(s, xs) - (x1 - x0)) ** 2).mean()
        opt.zero_grad(), loss.backward(), opt.step()


def ode_sample(model: MLP, n: int, steps: int = 50) -> torch.Tensor:
    x = torch.randn(n, 2)
    with torch.no_grad():
        for i in range(steps):
            x = x + model(i / steps, x) / steps
    return x


def summary(x: torch.Tensor) -> dict[str, float]:
    k, on = modes(x)
    return {"recompensee": reward(x).mean().item(), "sur_un_mode": on.float().mean().item(),
            **{f"mode{j}": ((k == j) & on).float().mean().item() for j in range(8)}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--groups", type=int, default=16)
    p.add_argument("--group", type=int, default=16)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--a", type=float, default=0.7)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1e-3)
    p.add_argument("--chunks", type=int, default=4)
    a = p.parse_args()
    torch.manual_seed(0)

    model = MLP()
    pretrain(model)
    ref = copy.deepcopy(model).requires_grad_(False)
    before = ode_sample(model, 4000)
    print("avant  ", {k: round(v, 3) for k, v in summary(before).items()}, flush=True)

    opt = torch.optim.Adam(model.parameters(), a.lr)
    for it in range(a.iters):
        xs, lps = rollout(model, torch.randn(a.groups * a.group, 2), a.steps, a.a)
        r = reward(xs[-1])
        adv = group_advantages(r, a.group)
        st = update(model, ref, opt, xs, lps, adv, a.steps, a.a, a.clip, a.beta, a.chunks,
                    params=list(model.parameters()))
        if it % 50 == 0 or it == a.iters - 1:
            print(f"it {it:4d}  récompense (EDS) {r.mean().item():.3f}  "
                  + "  ".join(f"{k} {v:.4f}" for k, v in st.items()), flush=True)
    after = ode_sample(model, 4000)
    s_after = summary(after)
    print("après  ", {k: round(v, 3) for k, v in s_after.items()}, flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, x, title in ((axes[0], before, "flow de départ"), (axes[1], after, "après Flow-GRPO")):
        ax.scatter(*x.T.numpy(), s=1, alpha=0.3, color="#455a64")
        for j, c in enumerate(CENTERS):
            ax.add_patch(plt.Circle(c.tolist(), 3 * STD, fill=False,
                                    color="#2e7d32" if j in REWARDED else "#c62828", lw=1.5))
        s = summary(x)
        ax.set_title(f"{title} : récompensés {s['recompensee']:.0%}, sur un mode {s['sur_un_mode']:.0%}")
        ax.set_aspect("equal"), ax.set_xlim(-3, 3), ax.set_ylim(-3, 3)
    fig.suptitle("Problème jouet : modes récompensés en vert (récompense non dérivable)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)


if __name__ == "__main__":
    main()
