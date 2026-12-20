"""Perte de flow matching et échantillonneur. Convention : t=0 bruit, t=1 donjon."""
from __future__ import annotations

import torch
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher

from .model import center

# Couplage indépendant, et non par transport optimal : apparier bruit et données au
# sein d'un lot mélangerait des graphes différents et biaiserait le conditionnement.
_matcher = ConditionalFlowMatcher(sigma=0.0)


def loss_fn(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    x1, mask = batch["x"], batch["mask"]
    x0 = center(torch.randn_like(x1), mask)
    t, xt, ut = _matcher.sample_location_and_conditional_flow(x0, x1)
    v = model(t, xt, batch["types"], batch["rel"], mask)
    return ((v - ut) ** 2 * mask[..., None]).sum() / (mask.sum() * x1.shape[-1])


@torch.no_grad()
def sample(model, batch: dict[str, torch.Tensor], steps: int = 50) -> torch.Tensor:
    """Intègre dx/dt = v de 0 à 1 par Euler."""
    mask = batch["mask"]
    x = center(torch.randn(*mask.shape, 4, device=mask.device), mask)
    for i in range(steps):
        t = torch.full((len(x),), i / steps, device=x.device)
        x = x + model(t, x, batch["types"], batch["rel"], mask) / steps
    return x
