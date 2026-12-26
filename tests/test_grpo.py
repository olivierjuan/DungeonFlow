"""Cœur de Flow-GRPO : EDS de mêmes marginales, log-probabilités, avantages."""
import pytest
import torch

from dungeonflow.grpo import group_advantages, grpo_loss, log_prob, rollout, sde_step

MU, SIGMA = 2.0, 0.5


def exact_velocity(s: float, x: torch.Tensor) -> torch.Tensor:
    """Vitesse exacte du flow de N(0, 1) vers N(MU, SIGMA²) par interpolation linéaire."""
    var = s * s * SIGMA ** 2 + (1 - s) ** 2
    x1 = MU + s * SIGMA ** 2 * (x - s * MU) / var
    return (x1 - x) / (1 - s)


def test_sde_without_noise_is_euler():
    x, v = torch.randn(4, 3, 4), torch.randn(4, 3, 4)
    nxt, mean, _ = sde_step(v, x, 0.3, 0.02, 0.0)
    assert torch.allclose(nxt, x + 0.02 * v) and torch.allclose(mean, nxt)


@pytest.mark.parametrize("a", [0.0, 0.7, 1.2])
def test_sde_preserves_marginals(a):
    """Quel que soit le bruit, la loi finale reste N(MU, SIGMA²)."""
    torch.manual_seed(0)
    xs, _ = rollout(exact_velocity, torch.randn(40000, 1), 200, a)
    assert xs[-1].mean().item() == pytest.approx(MU, abs=0.02)
    assert xs[-1].std().item() == pytest.approx(SIGMA, abs=0.02)


def test_centered_noise_with_mask():
    """Le bruit des positions est centré sur les éléments réels ; nul sur le padding."""
    mask = torch.tensor([[True, True, True, False]])
    x = torch.zeros(1, 4, 4)
    nxt, mean, _ = sde_step(torch.zeros_like(x), x, 0.5, 0.05, 0.7, mask)
    noise = nxt - mean
    assert torch.allclose(noise[0, :3, :2].mean(0), torch.zeros(2), atol=1e-6)
    assert (noise[0, 3] == 0).all()


def test_log_prob_and_advantages():
    x, mean = torch.randn(6, 5, 4), torch.randn(6, 5, 4)
    lp = log_prob(x, mean, 0.3)
    assert lp.shape == (6,)
    assert torch.allclose(log_prob(mean, mean, 0.3), torch.zeros(6))
    adv = group_advantages(torch.tensor([1., 2, 3, 10, 10, 10]), 3)
    assert torch.allclose(adv[:3].mean(), torch.tensor(0.), atol=1e-6)
    assert torch.allclose(adv[3:], torch.zeros(3))  # groupe uniforme : aucun signal


def test_grpo_loss_pushes_good_samples_up():
    """Un avantage positif fait monter la log-probabilité de sa transition."""
    lp = torch.zeros(2, requires_grad=True)
    loss, frac = grpo_loss(lp, torch.zeros(2), torch.tensor([1., -1.]), 0.2)
    loss.backward()
    assert lp.grad[0] < 0 < lp.grad[1] and frac.item() == 0


def test_free_fraction():
    import numpy as np
    from dungeonflow.grpo import free_fraction
    s = np.array([[0, 0, 4, 4], [3, 0, 4, 4], [10, 0, 4, 4], [14, 0, 4, 4]])
    assert free_fraction(s) == 0.5  # 0 et 1 se chevauchent ; 2 et 3 se touchent seulement
