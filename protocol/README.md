# Protocole d'évaluation, version 1

Tous les résultats de l'article se mesurent ici, de la même façon pour toutes les
méthodes. Les constantes sont dans `src/dungeonflow/protocol.py`, les métriques dans
`src/dungeonflow/metrics.py`, et les tests dans `tests/test_protocol.py`. Changer une
définition, un seuil ou un fichier impose de passer à la version 2 et de tout remesurer.

## Fichiers

| Fichier | Contenu |
|---|---|
| `test_graphs.jsonl` | Jeu de test figé : 350 graphes de mission. SHA-256 `710ed8f3a3dd843482da98fe82add369a98c4407718eda6022d9dcb3f907f975`, vérifié par l'évaluation et par les tests |
| `dev_graphs.jsonl` | Jeu de développement : 140 graphes, mêmes tailles et même loi, pour tous les réglages |
| `edgar_60s.jsonl` | Référence : 2 plans d'Edgar par graphe de test, budget de 60 s par plan |

Les deux jeux se régénèrent à l'identique avec `python -m dungeonflow.protocol`.

## Jeux de graphes

- **Tailles** : 20, 30, 40 salles, dans la plage d'entraînement (jusqu'à 40) ; 50, 60, 80
  et 100 salles, au-delà.
- **Test** : 50 graphes par taille, seeds à partir de 1 000 000. **Développement** : 20
  par taille, seeds à partir de 950 000.
- **Loi** : la même grammaire et le même tirage des boucles et des verrous que
  `make_graphs` (jusqu'à n/10 boucles, 0 à 2 verrous).
- **Séparation** : les seeds d'entraînement restent sous 900 000, et `make_graphs` refuse
  les seeds du test. Les tests vérifient aussi qu'aucun graphe de test n'est isomorphe
  (hachage de Weisfeiler-Lehman, types et verrous compris) à un graphe d'entraînement ou
  de développement.
- **Règle** : les réglages (poids du guidage, choix d'un checkpoint, hyperparamètres du
  RL) se font sur le jeu de développement. Le jeu de test ne sert qu'aux tableaux finaux.

## Produire et évaluer des plans

Chaque méthode écrit ses plans au format d'Edgar : une ligne par plan, avec `graph_id`,
`rooms` (coin bas-gauche, largeur, hauteur), `corridors` (ou `null`), `source`, `sample`,
`seconds`, `error`.

```sh
# Modèle : 16 plans par graphe, 50 pas d'Euler
python -m dungeonflow.sample_plans runs/v0/last.pt runs/v0/plans_test.jsonl
# Évaluation : un tableau par méthode, une ligne par taille
python -m dungeonflow.evaluate protocol/edgar_60s.jsonl runs/v0/plans_test.jsonl \
    --train data/plans_v0.jsonl --out runs/v0/eval_test.json
```

L'évaluation refuse un fichier dont les graphes ne sont pas ceux du jeu, ou dont il
manque des graphes à une taille.

## Définitions

### Accrochage à la grille

Les plans sont continus ; on arrondit d'abord largeur et hauteur à l'entier le plus
proche, puis le coin. Un plan déjà entier, comme ceux d'Edgar, est inchangé.

### Validité

Un plan accroché est **valide** si :

1. chaque côté de salle mesure au moins 3 cases, de quoi placer une porte ;
2. aucune paire de salles ne se chevauche (se toucher par un côté est permis) ;
3. chaque arête du graphe est réalisée :
   - soit par une **porte directe** entre deux salles accolées ;
   - soit par un **couloir droit** de largeur 1 et de longueur 1 à 6 cases, dont chaque
     bout touche une des deux salles, et qui ne chevauche aucune autre salle ;
   - dans les deux cas, la porte mesure 1 case et se trouve à au moins 1 case de chaque
     coin, sur chacune des deux salles ;
4. les couloirs ne se chevauchent pas entre eux.

Ces règles reprennent les gabarits d'Edgar (`edgar_gen/Program.cs`). Elles autorisent
aussi les portes directes et les couloirs de longueur impaire, qu'Edgar n'utilise pas :
un générateur n'est pas pénalisé pour une solution jouable différente du professeur.

Si la méthode génère ses couloirs (Edgar, ou le modèle avec couloirs de l'étape A3),
chacun doit respecter ces règles. Sinon, l'évaluation cherche une affectation de couloirs
par satisfaction de contraintes (`metrics._assign`), avec un budget de 100 000 choix
au-delà duquel le plan est déclaré invalide. Ce cas ne s'est jamais présenté sur les
plans d'Edgar.

**Contrôle** : les plans d'Edgar, soit 4 986 plans d'entraînement et de développement de
10 à 80 salles et les plans de référence du test, sont tous valides, avec leurs propres couloirs comme avec la
recherche automatique.

Un plan non produit (échec, délai dépassé) compte comme invalide.

### Mesures graduées

Quand presque aucun plan n'est valide, deux mesures départagent les méthodes, après
accrochage et sur les plans produits :

- **sans chevauch.** : part des plans sans aucune paire de salles qui se chevauchent ;
- **arêtes OK** : part des arêtes réalisables isolément, par une porte directe ou au
  moins un couloir candidat. Elle ignore les conflits entre couloirs.

Les mesures continues, avant accrochage, sont aussi rapportées : **chevauch.** (aire des
chevauchements rapportée à l'aire des salles) et **écart** (distance de Manhattan moyenne
entre salles reliées, en cases).

### pass@k

Probabilité qu'au moins un plan valide figure parmi k plans tirés pour un graphe.
Estimateur sans biais à partir de c plans valides sur n (Chen et al., 2021) :
`1 − C(n−c, k) / C(n, k)`, moyenné sur les graphes. Les modèles produisent n = 16 plans
par graphe (k = 1, 2, 4, 16) ; Edgar n = 2 (k = 1, 2).

### Diversité

Distance moyenne entre les paires de plans d'un même graphe, sur les 8 premiers plans
produits. La distance entre deux plans est l'erreur absolue moyenne par coordonnée
(x, y, largeur, hauteur), en cases, après centrage, minimisée sur les 8 symétries du
carré et sur les permutations de salles indiscernables (même signature de
Weisfeiler-Lehman). Deux plans qui ne diffèrent que par une translation, une symétrie ou
l'échange de deux culs-de-sac identiques sont à distance nulle.

### Nouveauté

Distance d'un plan au plan d'entraînement le plus proche de même nombre de salles.
Les graphes diffèrent et les salles ne se correspondent pas : c'est une distance de
Chamfer entre ensembles de boîtes centrées, minimisée sur les 8 symétries. Elle n'est
définie qu'aux tailles d'entraînement. Elle sert à détecter la copie de plans vus ; la
référence est la nouveauté des plans d'Edgar sur les graphes de test, par rapport au
même ensemble d'entraînement.

### Temps

- **Edgar** : un seul passage avec 60 s par plan, 4 threads sur un MacBook Pro M1
  (4 cœurs performance et 4 cœurs efficacité). « Réussi à 10 s » signifie réussi en
  10 s ou moins dans ce passage. C'est légitime parce qu'Edgar est déterministe à seed
  fixée : sur 28 plans de 40 et 50 salles, les passages à 10 s et à 60 s donnent des plans
  identiques. Le temps mesuré varie en revanche d'un passage à l'autre, jusqu'à un
  facteur 3 pour un même plan (0,46 s contre 1,61 s) ; un plan proche des 10 s peut donc
  basculer d'un côté ou de l'autre.
- **Modèles** : temps d'un lot divisé par sa taille (lots de 256 plans au plus, GPU du M1
  via MPS, synchronisé avant la mesure).

## Résultats de référence

Voir `paper/resultats_preliminaires.md`.
