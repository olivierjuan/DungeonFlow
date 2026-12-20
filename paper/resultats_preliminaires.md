# Résultats préliminaires

Mesurés le 20 décembre 2026 sur un MacBook Pro M1 (GPU 8 cœurs), branche `squelette`.
Ce sont des résultats exploratoires : un seul entraînement et une seule seed par
configuration. Les commandes pour les reproduire sont en fin de document.

## Configuration

- **Graphes** : grammaire de `graphs.py`, avec 10, 15, 20, 30 ou 40 salles, de 0 à
  4 boucles et de 0 à 2 paires clé/porte. Graphes planaires, connexes, de degré au plus
  4, toujours finissables.
- **Plans** : Edgar-DotNet 2.0.0-alpha.1. Salles rectangulaires de 6×6 à 10×10, boss en
  12×12 ou 10×14, couloirs droits d'une case de large et de 2, 4 ou 6 cases de long.
- **Données** : 1 000 graphes × 5 plans, soit 4 842 plans réussis. Découpage par
  graphe : 4 355 plans d'entraînement, 487 de test. Les 8 symétries du carré sont
  appliquées pendant l'entraînement.
- **Modèle** : transformer de 6 couches, dimension 128, 8 têtes, modulation par le temps
  (adaLN), biais d'attention appris selon la relation entre salles (distance dans le
  graphe de 1 à 5, au-delà, ou porte verrouillée). 1,8 million de paramètres. Une salle
  est un token `(x, y, largeur, hauteur)` normalisé ; les couloirs ne sont pas encore
  modélisés.
- **Apprentissage** : flow matching conditionnel avec couplage indépendant (`torchcfm`,
  σ = 0), AdamW, taux d'apprentissage 5·10⁻⁴ en OneCycle, lots de 128 regroupés par
  taille. Échantillonnage par Euler en 50 pas.

## 1. Banc d'essai d'Edgar

100 graphes neufs, un plan par graphe, au plus 10 s par plan, un seul thread.

| Salles | Réussite | Temps médian | p95 |
|---|---|---|---|
| 10 | 100 % | 0,005 s | 0,015 s |
| 15 | 100 % | 0,006 s | 0,017 s |
| 20 | 100 % | 0,011 s | 0,050 s |
| 30 | 100 % | 0,040 s | 0,568 s |
| 40 | 90 % | 0,047 s | 10,0 s |

Les deux échecs sont des graphes de 40 salles avec 3 boucles ou plus. Sur les 5 000 plans
du jeu de données (5 s maximum, 4 threads) : 87 % de réussite à 40 salles, 97 % à 30.

## 2. Test de surapprentissage

10 donjons de 10 à 40 salles, un plan par donjon, 4 000 pas. Le modèle les reproduit à
**0,037 case** près en moyenne (0,062 au pire), en appariant les salles indiscernables,
sans chevauchement. Toute la chaîne (perte, masques, conditionnement par le graphe,
échantillonneur) fonctionne.

## 3. Entraînement `v0`

20 000 pas, 24 minutes. Mesures sur 64 graphes de test, avec un plan par graphe.

| Pas | Perte de validation | Chevauchement | Écart entre salles reliées (cases) |
|---|---|---|---|
| 1 000 | 0,770 | 0,208 | 6,56 |
| 4 000 | 0,685 | 0,062 | 4,19 |
| 10 000 | 0,663 | 0,035 | 3,58 |
| 20 000 | 0,645 | **0,020** | **3,54** |
| *Edgar* | | *0,000* | *environ 3,9* |

Le chevauchement est la surface des intersections deux à deux, rapportée à la surface
totale des salles. La perte de validation baissait encore à la fin.

## 4. Généralisation en taille

Mêmes graphes neufs pour les deux méthodes, 30 graphes par taille. Le modèle génère
4 plans par graphe, Edgar 1 plan (10 s maximum, 4 threads). « Propre » veut dire moins
de 1 % de surface en chevauchement, sur le plan brut, sans réparation.

| Salles | Modèle : chevauch. | Modèle : propres | Modèle : écart | Edgar : réussite | Edgar : temps médian | Edgar : écart |
|---|---|---|---|---|---|---|
| 20 | 0,016 | 39 % | 3,48 | 100 % | 0,02 s | 3,99 |
| 30 | 0,022 | 19 % | 3,61 | 97 % | 0,05 s | 3,88 |
| 40 | 0,033 | 6 % | 3,53 | 100 % | 0,17 s | 4,07 |
| 50 | 0,042 | 0 % | 3,65 | **77 %** | 1,3 s | 4,00 |
| 60 | 0,061 | 0 % | 3,55 | **60 %** | 2,2 s | 4,00 |
| 80 | 0,087 | 0 % | 3,56 | **47 %** | 10 s (délai) | 3,91 |

Quand Edgar réussit, son plan n'a aucun chevauchement.

**Temps de génération du modèle** (50 pas d'Euler, GPU M1) :

| Salles | Un plan seul | Par plan, en lot de 30 |
|---|---|---|
| 20 | 91 ms | 6,3 ms |
| 40 | 87 ms | 14,7 ms |
| 80 | 88 ms | 40,2 ms |

**Figure** : `figures/plans_v0_20-80_salles.png`, trois plans bruts par taille, les
chevauchements en rouge.

### Lecture

- Edgar décroche au-delà de 40 salles. Le modèle produit toujours un plan, et sa qualité
  baisse progressivement avec la taille, sans effondrement : c'est la marge visée par
  l'affinage.
- Même dans la plage d'entraînement, le modèle n'atteint pas Edgar : il reste 2 à 3 %
  de chevauchement.
- Le modèle place les salles reliées trop près (écart de 3,5 contre 4 cases environ).
  Sur la figure, la plupart des chevauchements sont de fines lamelles entre salles
  voisines, rarement des empilements. C'est cohérent avec l'absence de couloirs dans le
  modèle.

## 5. Notes techniques

- **Gradient d'embedding lent sur MPS.** Avec `nn.Embedding` pour le biais de relation,
  un pas passait de 119 à 300 ms dès que les gradients devenaient non nuls : son gradient
  accumule 204 800 indices dans 8 lignes. Remplacé par un produit avec un one-hot.
  Trouvé en chronométrant chaque opération ATen avec synchronisation du GPU.
- **Regroupement des lots par taille.** Le padding passe de 43 % à 3 %, et le pas de
  148 à 71 ms. À temps égal, la perte de validation est meilleure (0,727 en 84 s contre
  161 s sans regroupement) ; à nombre de pas égal, elle est légèrement moins bonne
  (0,707 contre 0,692 après 2 400 pas).
- **Demi-précision.** Aucun gain sur M1 (148 ms dans les deux cas sans regroupement,
  82 ms contre 71 ms avec). Option `--fp16` désactivée par défaut.

## Reproduire

Depuis la racine du dépôt, avec `DOTNET_ROOT=$PWD/.dotnet` :

```sh
# Banc d'essai d'Edgar
uv run python -m dungeonflow.make_graphs data/bench_graphs.jsonl --count 100
edgar_gen/bin/Release/net8.0/edgar_gen data/bench_graphs.jsonl data/bench.jsonl 1 10 1
uv run python -m dungeonflow.bench data/bench.jsonl

# Jeu de données, surapprentissage et entraînement
uv run python -m dungeonflow.make_graphs data/graphs_v0.jsonl --count 1000 --seed 100000
edgar_gen/bin/Release/net8.0/edgar_gen data/graphs_v0.jsonl data/plans_v0.jsonl 5 5 4
uv run python -m dungeonflow.overfit data/bench.jsonl
uv run python -m dungeonflow.train data/plans_v0.jsonl --name v0

# Généralisation en taille
uv run python -m dungeonflow.make_graphs data/sizes_graphs.jsonl --count 180 --sizes 20 30 40 50 60 80 --seed 900000
edgar_gen/bin/Release/net8.0/edgar_gen data/sizes_graphs.jsonl data/sizes_edgar.jsonl 1 10 4
uv run python -m dungeonflow.eval_sizes runs/v0/last.pt data/sizes_graphs.jsonl data/sizes_edgar.jsonl
uv run python -m dungeonflow.plot_sizes runs/v0/last.pt data/sizes_graphs.jsonl paper/figures/plans_v0_20-80_salles.png
```

Les temps dépendent de la machine, et les échecs d'Edgar dépendent du délai et de la
charge de la machine.
