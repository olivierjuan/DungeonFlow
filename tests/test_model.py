import numpy as np
import pytest
import torch

from dungeonflow.data import Dungeons, SizeBatches, augment, boxes, collate, denormalize, split_by_graph
from dungeonflow.flow import _matcher, loss_fn
from dungeonflow.graphs import generate, to_record
from dungeonflow.metrics import matched_error, mean_gap, overlap_ratio
from dungeonflow.model import VelocityField


def fake(seed, n):
    r = to_record(generate(seed, n, 1, 1), seed, seed)
    rng = np.random.default_rng(seed)
    r["rooms"] = [dict(zip("xywh", map(int, [*rng.integers(0, 60, 2), *rng.integers(6, 12, 2)])))
                  for _ in range(n)]
    return r


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = VelocityField(32, 2, 4).eval()
    for p in m.parameters():  # les couches initialisées à zéro masqueraient les erreurs
        torch.nn.init.normal_(p, std=0.2)
    return m


def batch(*recs):
    ds = Dungeons(list(recs), train=False)
    return collate([ds[i] for i in range(len(ds))])


def run(m, b):
    return m(torch.full((len(b["x"]),), 0.3), b["x"], b["types"], b["rel"], b["mask"])


def test_padding_has_no_effect(model):
    alone, padded = run(model, batch(fake(1, 10))), run(model, batch(fake(1, 10), fake(2, 20)))
    assert alone.abs().max() > 1e-2
    assert torch.allclose(alone[0], padded[0, :10], atol=1e-4)
    assert (padded[0, 10:] == 0).all()


def test_permutation_equivariance(model):
    b, p = batch(fake(3, 12)), torch.randperm(12)
    q = {"x": b["x"][:, p], "types": b["types"][:, p], "rel": b["rel"][:, p][:, :, p], "mask": b["mask"]}
    assert torch.allclose(run(model, b)[:, p], run(model, q), atol=1e-4)


def test_graph_conditions_output(model):
    b = batch(fake(3, 12))
    assert not torch.allclose(run(model, b), run(model, {**b, "rel": torch.zeros_like(b["rel"])}), atol=1e-3)


def test_loss_backward():
    m = VelocityField(32, 2, 4)
    loss_fn(m, batch(fake(1, 10), fake(2, 15))).backward()
    assert m.head.weight.grad.abs().sum() > 0


def test_augment_preserves_geometry():
    r = fake(5, 15)
    b = boxes(r)
    out = [augment(b, k) for k in range(8)]
    assert len({o.tobytes() for o in out}) == 8
    for o in out:
        assert overlap_ratio(o) == pytest.approx(overlap_ratio(b))
        assert mean_gap(o, r) == pytest.approx(mean_gap(b, r))


def test_metrics_and_normalization():
    b = np.array([[0, 0, 4, 4], [2, 0, 4, 4]], dtype=np.float32)
    assert overlap_ratio(b) == pytest.approx(8 / 32)
    r = fake(5, 15)
    x = denormalize(batch(r)["x"])[0].numpy()
    ref = boxes(r)
    ref[:, :2] -= ref[:, :2].mean(0)
    assert np.allclose(x, ref, atol=1e-4) and matched_error(x, ref, r) < 1e-4


def test_split_has_no_leak():
    tr, te = split_by_graph([{"graph_id": i // 5} for i in range(100)])
    assert tr and te and not {r["graph_id"] for r in tr} & {r["graph_id"] for r in te}


def test_toy_2d_flow():
    """Valide perte, signe et sens du temps sur un mélange de deux gaussiennes."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(3, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64),
                              torch.nn.SiLU(), torch.nn.Linear(64, 2))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    centers = torch.tensor([[-3.0, 1.0], [3.0, 1.0]])
    for _ in range(1500):
        x1 = centers[torch.randint(2, (512,))] + 0.2 * torch.randn(512, 2)
        t, xt, ut = _matcher.sample_location_and_conditional_flow(torch.randn(512, 2), x1)
        loss = ((net(torch.cat([xt, t[:, None]], 1)) - ut) ** 2).mean()
        opt.zero_grad(), loss.backward(), opt.step()
    x = torch.randn(2000, 2)
    with torch.no_grad():
        for i in range(50):
            x = x + net(torch.cat([x, torch.full((2000, 1), i / 50)], 1)) / 50
    d = torch.cdist(x, centers)
    assert (d.min(1).values < 1).float().mean() > 0.93
    assert 0.4 < (d.argmin(1) == 0).float().mean() < 0.6


def test_size_batches_cover_everything_once():
    sizes = [10, 40, 15, 10, 20, 40, 15, 30] * 5
    batches = list(SizeBatches(sizes, 6))
    assert sorted(i for b in batches for i in b) == list(range(len(sizes)))
    assert len(batches) == len(SizeBatches(sizes, 6))
    padding = sum(max(sizes[i] for i in b) * len(b) - sum(sizes[i] for i in b) for b in batches)
    assert padding <= 4 * (40 - 10)  # au plus un lot mixte par frontière de taille
    assert list(SizeBatches(sizes, 6, seed=1)) != list(SizeBatches(sizes, 6, seed=2))
