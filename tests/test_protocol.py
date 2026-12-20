"""Protocole d'évaluation : jeu de test figé et métriques."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from dungeonflow import protocol
from dungeonflow.data import augment, boxes
from dungeonflow.graphs import MAX_DEGREE, from_record, is_playable
from dungeonflow.metrics import (NearestTraining, corridor_boxes, overlap_free, pass_at_k, plan_distance,
                                 realizable_edges, snap, validity)

ROOT = Path(__file__).resolve().parents[1]


def rec(n: int, edges: list[tuple[int, int]]) -> dict:
    return {"types": ["combat"] * n, "edges": [{"a": a, "b": b, "lock": None} for a, b in edges]}


def S(*b) -> np.ndarray:
    return np.array(b, dtype=np.int64)


# --- Jeu de test ---------------------------------------------------------------------

def _graph_hash(r: dict) -> str:
    g = from_record(r)
    for _, _, d in g.edges(data=True):
        d["k"] = str(d["lock"] is not None)
    return nx.weisfeiler_lehman_graph_hash(g, node_attr="type", edge_attr="k")


@pytest.fixture(scope="module")
def test_graphs() -> list[dict]:
    with open(protocol.TEST_GRAPHS) as f:
        return [json.loads(l) for l in f]


def test_testset_is_frozen(test_graphs):
    assert protocol.sha256(protocol.TEST_GRAPHS) == protocol.TEST_GRAPHS_SHA256
    assert Counter(len(r["types"]) for r in test_graphs) == {n: protocol.GRAPHS_PER_SIZE for n in protocol.TEST_SIZES}
    assert len({r["graph_id"] for r in test_graphs}) == len(test_graphs)


def test_testset_graphs_are_well_formed(test_graphs):
    for r in test_graphs:
        assert r["seed"] >= protocol.TEST_SEED_START
        g = from_record(r)
        assert nx.is_connected(g) and nx.check_planarity(g)[0] and is_playable(g)
        assert max(d for _, d in g.degree) <= MAX_DEGREE


def test_testset_disjoint_from_training(test_graphs):
    path = ROOT / "data" / "graphs_v0.jsonl"
    if not path.exists():
        pytest.skip("données d'entraînement absentes")
    with open(path) as f:
        train = {_graph_hash(json.loads(l)) for l in f}
    assert not train & {_graph_hash(r) for r in test_graphs}


def test_dev_set_disjoint_from_test(test_graphs):
    with open(protocol.DEV_GRAPHS) as f:
        dev = [json.loads(l) for l in f]
    assert all(protocol.DEV_SEED_START <= r["seed"] < protocol.TEST_SEED_START for r in dev)
    assert Counter(len(r["types"]) for r in dev) == {n: protocol.DEV_GRAPHS_PER_SIZE for n in protocol.TEST_SIZES}
    assert not {_graph_hash(r) for r in dev} & {_graph_hash(r) for r in test_graphs}


def test_make_graphs_refuses_test_seeds(tmp_path):
    cmd = [sys.executable, "-m", "dungeonflow.make_graphs", str(tmp_path / "g.jsonl"),
           "--count", "10", "--seed", str(protocol.TEST_SEED_START - 5)]
    assert subprocess.run(cmd, capture_output=True).returncode != 0


# --- Accrochage et validité ----------------------------------------------------------

def test_snap_rounds_sizes_then_corner():
    assert (snap(np.array([[3.0, 3.0, 6.0, 6.0]])) == [[0, 0, 6, 6]]).all()
    assert (snap(np.array([[3.2, 2.9, 5.8, 6.1]])) == [[0, 0, 6, 6]]).all()


@pytest.mark.parametrize("b, ok, why", [
    ((8, 0, 6, 6), True, ""),                          # couloir de 2 cases
    ((6, 0, 6, 6), True, ""),                          # salles accolées, porte directe
    ((8, 3, 6, 6), True, ""),                          # une seule position de porte possible
    ((8, 4, 6, 6), False, "arête non réalisable"),     # recouvrement trop court pour une porte
    ((13, 0, 6, 6), False, "arête non réalisable"),    # couloir de 7 cases, trop long
    ((10, 10, 6, 6), False, "arête non réalisable"),   # en diagonale
    ((5, 0, 6, 6), False, "chevauchement"),
    ((8, 0, 2, 6), False, "salle trop petite"),
])
def test_validity_two_rooms(b, ok, why):
    assert validity(S((0, 0, 6, 6), b), rec(2, [(0, 1)])) == (ok, why)


def test_unconnected_rooms_may_touch():
    assert validity(S((0, 0, 6, 6), (6, 0, 6, 6)), rec(2, []))[0]


def test_corridor_blocked_by_another_room():
    s = S((0, 0, 6, 6), (10, 0, 6, 6), (7, -3, 3, 12))
    assert validity(s, rec(3, [(0, 1)])) == (False, "arête non réalisable")
    assert validity(s[[0, 1]], rec(2, [(0, 1)]))[0]


def test_crossing_corridors_conflict():
    # A-B n'a qu'un couloir horizontal possible, C-D qu'un couloir vertical : ils se croisent.
    s = S((0, 0, 3, 3), (5, 0, 3, 3), (3, -4, 3, 3), (3, 3, 3, 3))
    assert validity(s, rec(4, [(0, 1)]))[0] and validity(s, rec(4, [(2, 3)]))[0]
    assert validity(s, rec(4, [(0, 1), (2, 3)])) == (False, "couloirs en conflit")


@pytest.mark.parametrize("c, ok", [
    ((6, 2, 2, 1), True),
    ((6, 0, 2, 1), False),   # porte dans le coin
    ((5, 2, 3, 1), False),   # entre dans la salle A
    ((6, 2, 2, 2), False),   # couloir trop large
])
def test_validity_with_given_corridors(c, ok):
    s = S((0, 0, 6, 6), (8, 0, 6, 6))
    assert validity(s, rec(2, [(0, 1)]), S(c))[0] == ok


def test_graded_diagnostics():
    s = S((0, 0, 6, 6), (8, 0, 6, 6), (30, 30, 6, 6))
    assert realizable_edges(s, rec(3, [(0, 1), (1, 2)])) == 0.5
    assert overlap_free(s) and not overlap_free(S((0, 0, 6, 6), (5, 5, 6, 6)))


# --- pass@k --------------------------------------------------------------------------

def test_pass_at_k():
    assert pass_at_k(4, 1, 1) == pytest.approx(0.25)
    assert pass_at_k(4, 1, 4) == 1.0
    assert pass_at_k(16, 0, 4) == 0.0
    assert pass_at_k(16, 4, 2) == pytest.approx(1 - (12 * 11) / (16 * 15))
    assert np.isnan(pass_at_k(2, 1, 4))


# --- Distances -----------------------------------------------------------------------

STAR = {"types": ["entree", "combat", "tresor", "tresor"],
        "edges": [{"a": 0, "b": 1, "lock": None}, {"a": 1, "b": 2, "lock": None}, {"a": 1, "b": 3, "lock": None}]}


def test_plan_distance_invariances():
    b = np.random.default_rng(0).normal(0, 10, (4, 4)) + [0, 0, 8, 8]
    assert plan_distance(b, b + [5, -3, 0, 0], STAR) == pytest.approx(0, abs=1e-9)
    for k in range(8):
        assert plan_distance(b, augment(b, k), STAR) == pytest.approx(0, abs=1e-9)
    assert plan_distance(b, b[[0, 1, 3, 2]], STAR) == pytest.approx(0, abs=1e-9)  # trésors interchangeables
    assert plan_distance(b, b[[2, 1, 0, 3]], STAR) > 1                             # entrée et trésor, non


def test_nearest_training():
    rng = np.random.default_rng(1)
    train = [rng.normal(0, 10, (5, 4)) + [0, 0, 8, 8] for _ in range(3)]
    nearest = NearestTraining(train)
    copy = augment(train[1], 6)[[4, 2, 0, 1, 3]] + [7, 7, 0, 0]
    assert nearest(copy) == pytest.approx(0, abs=1e-4)
    assert nearest(rng.normal(0, 10, (5, 4)) + [0, 0, 8, 8]) > 1
    assert np.isnan(nearest(train[0][:4]))


# --- Référence : tous les plans d'Edgar sont valides --------------------------------

def test_edgar_reference_plans_are_valid():
    if not protocol.EDGAR_PLANS.exists():
        pytest.skip("plans d'Edgar du protocole pas encore générés")
    with open(protocol.EDGAR_PLANS) as f:
        plans = [r for r in map(json.loads, f) if r["rooms"]]
    assert plans
    for r in plans:
        s = snap(boxes(r))
        assert validity(s, r, corridor_boxes(r)) == (True, ""), r["graph_id"]
        assert validity(s, r) == (True, ""), r["graph_id"]
