"""Résume un fichier de plans Edgar : réussite et temps par nombre de salles."""
import json
import sys
from collections import defaultdict

import numpy as np

from .data import boxes
from .metrics import mean_gap, overlap_ratio


def main() -> None:
    by_size = defaultdict(list)
    with open(sys.argv[1]) as f:
        for r in map(json.loads, f):
            by_size[len(r["types"])].append(r)
    print("salles  plans  réussite  médiane   p95 (s)  chevauchement  écart")
    for n, rs in sorted(by_size.items()):
        ok = [r for r in rs if r["rooms"]]
        t = [r["seconds"] for r in rs]
        ov = np.mean([overlap_ratio(boxes(r)) for r in ok]) if ok else float("nan")
        gap = np.mean([mean_gap(boxes(r), r) for r in ok]) if ok else float("nan")
        print(f"{n:6d} {len(rs):6d} {len(ok) / len(rs):9.0%} {np.median(t):8.3f} "
              f"{np.percentile(t, 95):9.3f} {ov:14.4f} {gap:6.2f}")


if __name__ == "__main__":
    main()
