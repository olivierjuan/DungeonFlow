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
# Couloirs comme éléments du plan (étape A3) : --corridors, ici et pour overfit
uv run python -m dungeonflow.train data/plans.jsonl --name v0c --corridors
uv run tensorboard --logdir runs                       # http://localhost:6006
```

Tests : `uv run pytest`.

## Évaluation (protocole figé)

Toute comparaison de méthodes passe par le jeu de test figé de `protocol/` (350 graphes
de 20 à 100 salles) et un script unique. Définitions et règles : `protocol/README.md`.

```sh
uv run python -m dungeonflow.sample_plans runs/v0/last.pt runs/v0/plans_test.jsonl
uv run python -m dungeonflow.evaluate protocol/edgar_60s.jsonl runs/v0/plans_test.jsonl \
    --train data/plans_v0.jsonl --out runs/v0/eval_test.json
```

Les réglages se font sur `protocol/dev_graphs.jsonl` (option `--graphs` des deux scripts).

## Performances (M1, lots de 128)

| Réglage | Temps par pas | Remarque |
|---|---|---|
| Lots mélangés | 148 ms | 43 % de padding |
| Lots regroupés par taille (par défaut) | 71 ms | Même perte atteinte en deux fois moins de temps, légèrement moins bonne à pas égal |
| `--fp16` | aucun gain | Le GPU du M1 calcule aussi vite en float32 ; option gardée pour les GPU NVIDIA |

## Organisation

| Fichier | Rôle |
|---|---|
| `graphs.py` | Grammaire de graphes et vérification de jouabilité |
| `edgar_gen/` | Graphes vers plans avec Edgar (C#) |
| `data.py` | Normalisation, 8 symétries, relations entre éléments, graphe subdivisé par les couloirs, découpage par graphe |
| `model.py` | Transformer équivariant, attention biaisée par la distance dans le graphe ; avec ou sans couloirs |
| `flow.py` | Perte de flow matching (torchcfm) et échantillonneur d'Euler |
| `metrics.py` | Accrochage, validité, pass@k, diversité, nouveauté, chevauchement, écart |
| `protocol.py` | Constantes du protocole, génération des jeux de test et de développement |
| `sample_plans.py` | Plans d'un modèle sur un jeu de graphes, au format d'Edgar |
| `evaluate.py` | Évaluation unique : un tableau par méthode, une ligne par taille |
