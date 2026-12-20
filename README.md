# DungeonFlow

Flow matching conditionnel pour placer les salles d'un donjon à partir de son graphe de
mission. Les plans d'entraînement viennent d'[Edgar-DotNet](https://github.com/OndrejNepozitek/Edgar-DotNet) (MIT).

## Installation

```sh
uv sync
curl -fsSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 8.0 --install-dir .dotnet --no-path
export DOTNET_ROOT=$PWD/.dotnet
.dotnet/dotnet build edgar_gen -c Release
```

## Chaîne complète

```sh
# 1. Graphes de mission (grammaire : boucles, clés et portes, toujours finissables)
uv run python -m dungeonflow.make_graphs data/graphs.jsonl --count 1000
# 2. Plans Edgar : 5 par graphe, 5 s max par plan, 4 threads
edgar_gen/bin/Release/net8.0/edgar_gen data/graphs.jsonl data/plans.jsonl 5 5 4
uv run python -m dungeonflow.bench data/plans.jsonl   # réussite et temps par taille
# 3. Vérification : reproduire 10 donjons (image dans runs/overfit.png)
uv run python -m dungeonflow.overfit data/plans.jsonl
# 4. Entraînement
uv run python -m dungeonflow.train data/plans.jsonl --name v0
uv run tensorboard --logdir runs                       # http://localhost:6006
```

Tests : `uv run pytest`.

## Organisation

| Fichier | Rôle |
|---|---|
| `graphs.py` | Grammaire de graphes et vérification de jouabilité |
| `edgar_gen/` | Graphes vers plans avec Edgar (C#) |
| `data.py` | Normalisation, 8 symétries, relations entre salles, découpage par graphe |
| `model.py` | Transformer équivariant, attention biaisée par la distance dans le graphe |
| `flow.py` | Perte de flow matching (torchcfm) et échantillonneur d'Euler |
| `metrics.py` | Chevauchement, écart entre salles reliées, erreur à permutation près |
