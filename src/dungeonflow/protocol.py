"""Protocole d'évaluation figé : jeux de test, budgets, seuils.

Tout résultat de l'article se mesure sur `protocol/test_graphs.jsonl` avec
`python -m dungeonflow.evaluate`. Ne rien changer ici sans changer de version de
protocole (`VERSION`) : les résultats de versions différentes ne se comparent pas.

Les réglages (poids du guidage, choix de checkpoint...) se font sur
`protocol/dev_graphs.jsonl`, jamais sur le jeu de test.

Usage : python -m dungeonflow.protocol   (régénère les deux jeux et affiche leurs SHA-256)
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from .graphs import generate, to_record

VERSION = 1

# Graphes de test : 50 par taille, de 20 à 100 salles. Les tailles 20 à 40 sont dans la
# plage d'entraînement, 50 à 100 au-delà.
TEST_SIZES = (20, 30, 40, 50, 60, 80, 100)
TRAIN_MAX_ROOMS = 40
GRAPHS_PER_SIZE = 50

# Les seeds d'entraînement et de développement restent sous TEST_SEED_START : les
# graphes de test ne peuvent donc pas sortir du même tirage. Les seeds de DEV_SEED_START
# à TEST_SEED_START sont réservées au développement.
TEST_SEED_START = 1_000_000
DEV_SEED_START = 900_000
DEV_GRAPHS_PER_SIZE = 20

ROOT = Path(__file__).resolve().parents[2]
TEST_GRAPHS = ROOT / "protocol" / "test_graphs.jsonl"
DEV_GRAPHS = ROOT / "protocol" / "dev_graphs.jsonl"
EDGAR_PLANS = ROOT / "protocol" / "edgar_60s.jsonl"
TEST_GRAPHS_SHA256 = "710ed8f3a3dd843482da98fe82add369a98c4407718eda6022d9dcb3f907f975"

# Edgar : un seul passage à 60 s par plan ; « réussi à 10 s » = réussi en 10 s ou
# moins dans ce même passage (le générateur est déterministe à seed fixée).
EDGAR_BUDGETS_S = (10, 60)
EDGAR_PLANS_PER_GRAPH = 2

# Échantillons par graphe pour les modèles, et les k rapportés pour pass@k.
MODEL_SAMPLES = 16
PASS_K = (1, 2, 4, 16)
# La diversité se mesure sur les premiers plans produits de chaque graphe (paires).
DIVERSITY_SAMPLES = 8


def test_params(seed: int, n: int) -> tuple[int, int]:
    """Boucles et verrous d'un graphe : même loi que `make_graphs`."""
    rng = random.Random(f"params-{seed}")
    return rng.randint(0, max(1, n // 10)), rng.randint(0, 2)


def make_graphs(start: int, per_size: int) -> list[dict]:
    out = []
    for s, n in enumerate(TEST_SIZES):
        for i in range(per_size):
            seed = start + s * 1000 + i
            g = generate(seed, n, *test_params(seed, n))
            out.append(to_record(g, seed, seed))  # graph_id = seed, unique et hors entraînement
    return out


def make_test_graphs() -> list[dict]:
    return make_graphs(TEST_SEED_START, GRAPHS_PER_SIZE)


def make_dev_graphs() -> list[dict]:
    return make_graphs(DEV_SEED_START + 50_000, DEV_GRAPHS_PER_SIZE)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    TEST_GRAPHS.parent.mkdir(exist_ok=True)
    for path, graphs in ((TEST_GRAPHS, make_test_graphs()), (DEV_GRAPHS, make_dev_graphs())):
        with open(path, "w") as f:
            for r in graphs:
                f.write(json.dumps(r) + "\n")
        print(path, sha256(path))


if __name__ == "__main__":
    main()
