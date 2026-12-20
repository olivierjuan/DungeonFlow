"""Écrit des graphes de mission en JSONL."""
import argparse
import json
import random

from .graphs import generate, to_record
from .protocol import TEST_SEED_START


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--sizes", type=int, nargs="+", default=[10, 15, 20, 30, 40])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.seed + a.count > TEST_SEED_START:
        p.error(f"les seeds à partir de {TEST_SEED_START} sont réservées au jeu de test")
    with open(a.out, "w") as f:
        for i in range(a.count):
            seed = a.seed + i
            rng = random.Random(f"params-{seed}")
            n = a.sizes[i % len(a.sizes)]
            g = generate(seed, n, rng.randint(0, max(1, n // 10)), rng.randint(0, 2))
            f.write(json.dumps(to_record(g, i, seed)) + "\n")


if __name__ == "__main__":
    main()
