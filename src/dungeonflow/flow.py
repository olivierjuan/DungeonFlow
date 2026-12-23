"""Perte de flow matching et échantillonneur. Convention : t=0 bruit, t=1 donjon."""
from __future__ import annotations

import torch
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher

from .data import CORRIDOR, LOCKED, LOCKED_C, POS_SCALE, SIZE_SCALE, TOKEN_TYPES, denormalize
from .metrics import CORNER, DOOR, MIN_SIDE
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


def energy(b: torch.Tensor, batch: dict[str, torch.Tensor], locked: int = LOCKED,
           margin: float = 0.0, parts: bool = False):
    """Énergie d'un plan, en cases, par plan du lot : (B,).

    `b` : boîtes centrées en cases (B, n, 4). Cinq termes :
    - chevauchement : aire d'intersection de chaque paire d'éléments (salles et couloirs).
      Les paires non reliées sont élargies de `margin` cases de chaque côté, pour que
      l'arrondi à la grille ne recrée pas de chevauchement ;
    - écart : carré de la distance séparant deux éléments reliés (relation 1, ou
      `locked` pour une arête verrouillée : salles voisines, ou salle et son couloir). Il
      impose aussi qu'un couloir ait la longueur de l'espace entre ses salles ;
    - alignement de deux éléments reliés : un couloir doit tenir, sur l'axe de sa
      largeur, dans le côté de sa salle à CORNER cases des angles ; deux salles reliées
      directement doivent se faire face sur au moins MIN_SIDE cases, sur l'axe le plus
      favorable ;
    - taille : carré du manque sous MIN_SIDE pour chaque côté de salle ;
    - forme : un couloir a la largeur DOOR et une longueur d'au moins 1.

    Avec `parts`, renvoie le dictionnaire des six termes au lieu de leur somme.
    """
    mask, rel = batch["mask"], batch["rel"]
    pair = (mask[:, :, None] & mask[:, None, :]).triu(1)
    linked = pair & ((rel == 1) | (rel == locked))
    corr = batch["types"] == TOKEN_TYPES.index(CORRIDOR)
    c, s = b[..., :2], b[..., 2:]
    lo, hi = c - s / 2, c + s / 2
    pad = margin * (~linked)[..., None]
    inter = (torch.minimum(hi[:, :, None], hi[:, None]) - torch.maximum(lo[:, :, None], lo[:, None]))
    overlap = ((inter + 2 * pad).clamp(min=0).prod(-1) * pair).sum((1, 2))
    sep = ((c[:, :, None] - c[:, None]).abs() - (s[:, :, None] + s[:, None]) / 2).clamp(min=0)
    gap = ((sep ** 2).sum(-1) * linked).sum((1, 2))
    # Alignement. Salle–couloir : le couloir (j ou i) doit tenir dans [lo + CORNER, hi − CORNER]
    # de la salle sur l'axe de sa largeur. Salle–salle : recouvrement des projections ≥ MIN_SIDE.
    li, hi_ = lo[:, :, None], hi[:, :, None]
    lj, hj = lo[:, None], hi[:, None]
    in_i = (lj + CORNER - li).clamp(min=0) + (hi_ - hj + CORNER).clamp(min=0)  # i dans j
    in_j = (li + CORNER - lj).clamp(min=0) + (hj - hi_ + CORNER).clamp(min=0)  # j dans i
    face = (MIN_SIDE - inter).clamp(min=0)
    # Salle–couloir : sur l'axe de la largeur du couloir (son plus petit côté), et non sur
    # le plus favorable, sinon un couloir court « tiendrait » dans la salle par sa longueur.
    width_ax = s.argmin(-1)  # (B, n)
    in_i = in_i.gather(-1, width_ax[:, :, None, None].expand(*in_i.shape[:3], 1))[..., 0]
    in_j = in_j.gather(-1, width_ax[:, None, :, None].expand(*in_j.shape[:3], 1))[..., 0]
    ci, cj = corr[:, :, None], corr[:, None, :]
    deficit = torch.where(ci & ~cj, in_i, torch.where(cj & ~ci, in_j, face.min(-1).values))
    align = ((deficit ** 2) * linked).sum((1, 2))
    room = mask & ~corr
    small = ((MIN_SIDE - s).clamp(min=0) ** 2).sum(-1).mul(room).sum(1)
    # Forme d'un couloir : largeur DOOR, longueur d'au moins 1. Sans ce terme, un couloir
    # s'aplatit à largeur nulle pour ne plus rien chevaucher.
    shape = (((s.min(-1).values - DOOR) ** 2 + (1 - s.max(-1).values).clamp(min=0) ** 2)
             * (mask & corr)).sum(1)
    terms = {"chevauchement": overlap, "ecart": gap, "alignement": align, "taille": small, "forme": shape}
    return terms if parts else sum(terms.values())


_SCALE = torch.tensor([POS_SCALE, POS_SCALE, SIZE_SCALE, SIZE_SCALE])


@torch.no_grad()
def sample(model, batch: dict[str, torch.Tensor], steps: int = 50,
           guide: float = 0.0, power: float = 1.0, margin: float = 0.0,
           clip: float = 0.0) -> torch.Tensor:
    """Intègre dx/dt = v de 0 à 1 par Euler.

    Avec `guide` > 0 (guidage par gradient, étape B1), la vitesse est corrigée à chaque pas
    par le gradient de `energy` évalué sur le plan final estimé x̂₁ = x + (1 − t)·v, sans
    rétropropagation à travers le modèle. Le déplacement imposé, en cases, vaut
    −λ(t)·∇E(x̂₁) par unité de temps, avec λ(t) = guide · t^power ; il est ramené aux
    coordonnées normalisées en divisant par l'échelle de chaque coordonnée. `clip` > 0
    borne ce déplacement, par pas et par coordonnée, à `clip` cases.
    """
    mask = batch["mask"]
    x = center(torch.randn(*mask.shape, 4, device=mask.device), mask)
    scale = _SCALE.to(x.device)
    for i in range(steps):
        t = torch.full((len(x),), i / steps, device=x.device)
        v = model(t, x, batch["types"], batch["rel"], mask)
        if guide > 0:
            with torch.enable_grad():
                x1 = (x + (1 - t[:, None, None]) * v).detach().requires_grad_()
                g, = torch.autograd.grad(energy(denormalize(x1), batch, LOCKED_C if model.corridors else LOCKED, margin).sum(), x1)
            # ∇ par rapport aux coordonnées normalisées = ∇cases · échelle.
            step = guide * (i / steps) ** power * g / scale / steps  # déplacement en cases
            if clip > 0:  # borne le déplacement par pas, pour la stabilité d'Euler
                step = step.clamp(-clip, clip)
            v = v - step * steps / scale * mask[..., None]
        x = x + v / steps
    return x
