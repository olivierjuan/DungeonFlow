import networkx as nx
import pytest

from dungeonflow.graphs import MAX_DEGREE, from_record, generate, is_playable, reachable, to_record


@pytest.mark.parametrize("n", [10, 20, 40])
def test_invariants(n):
    for seed in range(300):
        g = generate(seed, n, n_loops=seed % (n // 10 + 1), n_locks=seed % 3)
        assert len(g) == n and nx.is_connected(g) and nx.check_planarity(g)[0]
        assert is_playable(g)
        assert max(d for _, d in g.degree) <= MAX_DEGREE
        assert g.number_of_edges() - n + 1 == seed % (n // 10 + 1)  # nombre de boucles
        assert sum(d["lock"] is not None for *_, d in g.edges(data=True)) == seed % 3
        for a, b, d in g.edges(data=True):
            if d["lock"] is not None:
                assert g.nodes[d["lock"]]["type"] == "cle"
                assert len(reachable(g, forbidden=(a, b))) < n  # la porte n'est pas contournable


def test_detects_unplayable():
    g = nx.Graph()
    for i, t in enumerate(["entree", "cle", "boss"]):
        g.add_node(i, type=t)
    g.add_edge(0, 1, lock=1)  # la clé est derrière sa propre porte
    g.add_edge(1, 2, lock=None)
    assert not is_playable(g)


def test_deterministic_roundtrip():
    r = to_record(generate(7, 20, 2, 2), 0, 7)
    assert r == to_record(generate(7, 20, 2, 2), 0, 7) == to_record(from_record(r), 0, 7)
