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

## 5. Protocole figé, version 1 (étape A2)

Jeu de test figé de `protocol/` : 50 graphes neufs par taille, de 20 à 100 salles.
Définitions complètes dans `protocol/README.md`. Le modèle `v0` génère 16 plans par
graphe ; Edgar 2 plans par graphe, en un seul passage à 60 s par plan, dont on tire
aussi le résultat à 10 s. Un plan est **valide** après accrochage à la grille s'il n'a
aucun chevauchement et si chaque paire de salles reliées l'est par une porte directe ou
par un couloir droit de 1 à 6 cases, aux règles de portes d'Edgar.

| Salles | Edgar 10 s : valides | Edgar 60 s : valides | Edgar 60 s : pass@2 | `v0` : valides | `v0` : sans chevauch. | `v0` : arêtes OK | Diversité Edgar / `v0` | Nouveauté Edgar / `v0` |
|---|---|---|---|---|---|---|---|---|
| 20 | 100 % | 100 % | 100 % | 0 % | 6 % | 62 % | 6,2 / 6,0 | 2,09 / 2,13 |
| 30 | 100 % | 100 % | 100 % | 0 % | 1 % | 59 % | 7,2 / 7,4 | 2,23 / 2,25 |
| 40 | 95 % | 98 % | 98 % | 0 % | 0 % | 56 % | 7,6 / 8,3 | 2,31 / 2,28 |
| 50 | 85 % | 95 % | 96 % | 0 % | 0 % | 54 % | 9,3 / 9,0 | – |
| 60 | 63 % | 79 % | 84 % | 0 % | 0 % | 50 % | 9,5 / 9,9 | – |
| 80 | 34 % | 47 % | 48 % | 0 % | 0 % | 46 % | 10,9 / 11,1 | – |
| 100 | 21 % | 32 % | 42 % | 0 % | 0 % | 41 % | 14,5 / 11,4 | – |

Diversité et nouveauté en cases par coordonnée. Celles d'Edgar ne portent que sur les
graphes où il a réussi, ce qui les rend moins fiables à 80 et 100 salles. Temps médian
d'un plan réussi d'Edgar : 0,03 s à 20 salles, 1,1 s à 80, 4 s à 100. Temps du modèle,
par plan en lots de 256 : 5 ms à 20 salles, 64 ms à 100. `pass@16` du modèle : 0 % à
toutes les tailles.

**Contrôle** : les 551 plans produits par Edgar sont tous valides, avec ses couloirs
comme avec la recherche automatique ; les 4 986 plans d'Edgar des données
d'entraînement et de développement aussi.

### Lecture

- **Avec un critère strict, `v0` ne produit aucun plan valide, même à 20 salles.**
  L'ancien critère « propre », moins de 1 % de surface chevauchée, en comptait 39 % :
  il masquait le défaut principal. Après accrochage, 38 à 59 % des paires de salles
  reliées ne peuvent pas être jointes par un couloir droit : elles sont en diagonale,
  trop décalées pour une porte, ou trop éloignées. S'y ajoutent des chevauchements
  résiduels dans presque tous les plans.
- **Ce n'est pas un défaut de diversité ni de mémorisation.** La diversité du modèle est
  celle d'Edgar, et sa distance aux plans d'entraînement aussi : il ne recopie pas.
- **Conséquences pour la suite.**
  - L'étape A3 (couloirs comme éléments) devient indispensable, et non une simple
    réponse aux relecteurs. Le modèle doit apprendre l'alignement qu'impose un couloir.
  - « Arêtes OK » et « sans chevauch. » fournissent les récompenses graduées de la
    phase B.
  - L'affinage doit d'abord rendre le modèle valide dans la plage d'entraînement, avant
    de viser les grandes tailles.
- **Edgar à 60 s** : 95 % à 50 salles, 79 % à 60, 47 % à 80, 32 % à 100. Le budget de
  60 s ne gagne que 10 à 16 points sur celui de 10 s : la difficulté d'Edgar n'est pas
  un manque de temps.

## 6. Couloirs comme éléments (étape A3)

Chaque arête du graphe devient un élément « couloir », inséré entre ses deux salles,
comme les portes de HouseDiffusion. Une salle et un couloir partagent la même
représentation : une boîte, un type, des relations. Les distances dans le graphe
subdivisé doublent ; elles sont tronquées à 10 sauts au lieu de 5. Le modèle `v0c`
reprend exactement les réglages de `v0` : 20 000 pas, lots de 128, 68 min sur M1.

**Surapprentissage** (10 donjons de `data/bench.jsonl`, 4 000 pas) : erreur moyenne de
0,055 case sur les salles et couloirs, maximum 0,087. Le critère de A3 (< 0,1) est
atteint.

**Jeu de développement** (`protocol/dev_graphs.jsonl`, 20 graphes par taille, 16 plans
par graphe). Seule la colonne « valides » tient compte des couloirs ; les autres ne
regardent que les salles, ce qui rend la comparaison avec `v0` équitable.

| Salles | Valides `v0` / `v0c` | Arêtes OK `v0` / `v0c` | Sans chevauch. `v0` / `v0c` | Chevauch. `v0` / `v0c` | Couloir prédit exact | Couloir à ≤ 1 case | Temps par plan `v0` / `v0c` |
|---|---|---|---|---|---|---|---|
| 20 | 0 % / 0 % | 62 % / **73 %** | 5 % / 2 % | 0,017 / 0,034 | 32 % | 66 % | 12 / 17 ms |
| 30 | 0 % / 0 % | 59 % / **70 %** | 2 % / 0 % | 0,024 / 0,044 | 26 % | 61 % | 20 / 32 ms |
| 40 | 0 % / 0 % | 57 % / **67 %** | 0 % / 0 % | 0,032 / 0,053 | 24 % | 58 % | 28 / 53 ms |
| 50 | 0 % / 0 % | 54 % / **62 %** | 0 % / 0 % | 0,044 / 0,066 | 19 % | 53 % | 40 / 79 ms |
| 60 | 0 % / 0 % | 51 % / **60 %** | 0 % / 0 % | 0,056 / 0,077 | 16 % | 49 % | 52 / 110 ms |
| 80 | 0 % / 0 % | 46 % / **53 %** | 0 % / 0 % | 0,089 / 0,113 | 13 % | 41 % | 97 / 214 ms |
| 100 | 0 % / 0 % | 41 % / **47 %** | 0 % / 0 % | 0,121 / 0,157 | 10 % | 33 % | 145 / 330 ms |

« Couloir prédit exact » : part des arêtes dont le couloir généré, une fois accroché,
est l'un des couloirs candidats entre les salles générées, ou dont les salles se
touchent. « À ≤ 1 case » : distance L1 au candidat le plus proche, sur les arêtes qui
en ont un. Diversité et nouveauté sont inchangées (5,95 et 2,10 à 20 salles). Recalculer
les couloirs à partir des seules salles ne change rien ici : les chevauchements entre
salles font échouer presque tous les plans avant l'examen des couloirs.

Figure : `figures/plans_v0c_dev.png`.

### Lecture

- **Les couloirs améliorent la structure.** « Arêtes OK » gagne 6 à 11 points à toutes
  les tailles, y compris au-delà de 40 salles. Le modèle place mieux les salles reliées
  côte à côte, alignées et à bonne distance.
- **Mais le chevauchement double à petite taille** (0,017 → 0,034 à 20 salles). En
  rapprochant les salles reliées, le modèle les fait davantage déborder les unes sur
  les autres. La validité reste à 0 %, et le verrou est désormais le chevauchement
  (98 à 100 % des plans), plus les arêtes.
- **Les couloirs ont la bonne forme, mais pas toujours la bonne longueur.** Le modèle
  ne prédit que des longueurs 2, 4 et 6, les seules présentes dans les données d'Edgar,
  en parts égales. Les salles générées laissent souvent un espace impair, ce qui crée
  un décalage d'une case. Le couloir et ses deux salles ne sont pas encore cohérents à
  la case près. C'est une erreur de précision, pas de structure.
- **Coût** : n + E éléments au lieu de n, avec E ≥ n − 1 arêtes, soit environ le double.
  Le temps est multiplié par 1,4 à 2,3, à cause de l'attention quadratique.
- **Conséquences pour la suite.**
  - A4 doit entraîner `v1` avec couloirs, puisqu'ils améliorent les arêtes sans nuire à
    la diversité.
  - L'énergie de B1 doit inclure la cohérence couloir–salles, c'est-à-dire la longueur
    d'un couloir égale à l'espace entre ses salles, en plus du chevauchement.
  - Le chevauchement résiduel, de l'ordre de la case, est la cible naturelle du
    guidage et du RL. Un modèle qui reproduit Edgar « à une case près » ne suffit pas.

## 7. Dataset de 10 000 graphes, modèle `v1` (étape A4)

10 000 graphes (seeds 200000 à 209999) × 5 plans d'Edgar, soit 50 000 plans ; `v1` est
entraîné 50 000 pas avec couloirs (156 min sur M1), les autres réglages étant ceux de
`v0c`. Jeu de développement, 16 plans par graphe.

| Salles | Arêtes OK `v0c` → `v1` | Chevauch. `v0c` → `v1` | Valides | Diversité `v1` |
|---|---|---|---|---|
| 20 | 73 % → **84 %** | 0,034 → 0,032 | 0 % | 5,97 |
| 30 | 70 % → **80 %** | 0,044 → 0,041 | 0 % | 7,04 |
| 40 | 67 % → **78 %** | 0,053 → 0,046 | 0 % | 7,97 |
| 50 | 62 % → **75 %** | 0,066 → 0,058 | 0 % | 8,48 |
| 60 | 60 % → **74 %** | 0,077 → 0,065 | 0 % | 9,62 |
| 80 | 53 % → **69 %** | 0,113 → 0,094 | 0 % | 10,43 |
| 100 | 47 % → **64 %** | 0,157 → 0,122 | 0 % | 11,23 |

- Pendant l'entraînement, la validité des plans affichés (graphes de validation de
  40 salles ou moins) atteint 1,6 %, et 3 % en recalculant les couloirs.
- Plus de données et de pas apportent 11 à 17 points d'arêtes OK, davantage au-delà de
  40 salles, mais le chevauchement ne baisse que de 10 à 20 %. Il reste le verrou : le
  modèle de base seul ne suffit pas, d'où les phases B (guidage) et D (RL).
- `v1` sert de référence pour la phase B.

## 8. Guidage par gradient (étape B1)

À chaque pas d'Euler, la vitesse est corrigée par le gradient d'une énergie évaluée sur
le plan final estimé x̂₁ = x + (1 − t)·v, sans rétropropagation à travers le modèle
(`flow.energy`, `sample(..., guide, power, margin, clip)`). Le déplacement imposé vaut
−λ·t^p·∇E, en cases. L'énergie, en cases, a cinq termes :
- chevauchement de toutes les paires, élargi de `margin` pour les paires non reliées ;
- écart entre éléments reliés ;
- alignement : un couloir tient dans le côté de sa salle, sur l'axe de sa largeur, à
  une case des angles ;
- taille minimale des salles ;
- forme des couloirs : largeur 1, longueur ≥ 1.

**Mise au point** (jeu de développement, 20, 40 et 60 salles, 4 plans par graphe) :
- Un guidage uniforme (p = 1) échange les arêtes contre le chevauchement : à λ = 10,
  « arêtes OK » passe de 83 % à 63 % à 20 salles.
- Trois défauts de la première énergie ont été trouvés en la minimisant directement :
  - sans marge, des chevauchements d'une fraction de case réapparaissent à
    l'accrochage ;
  - l'alignement pris sur l'axe le plus favorable laissait un couloir court « tenir »
    par sa longueur ;
  - sans terme de forme, les couloirs s'aplatissent à largeur nulle pour ne plus rien
    chevaucher.
- Concentrer le guidage en fin d'intégration est décisif : p = 8 vaut mieux que p = 1.
  Au-delà de λ ≈ 30, Euler diverge ; borner le déplacement par pas ne fait pas mieux.
- Configuration retenue : λ = 10, p = 8, marge 0,25 case, sans borne. Coût : +25 à
  +45 % de temps.

**Jeu de test** (16 plans par graphe ; Edgar dans la section 5) :

| Salles | Valides `v1` / guidé | Sans chevauch. `v1` / guidé | Arêtes OK `v1` / guidé | Chevauch. `v1` / guidé | Diversité `v1` / guidé |
|---|---|---|---|---|---|
| 20 | 0 % / 0 % | 4 % / **68 %** | 83 % / 81 % | 0,031 / 0,001 | 6,07 / 6,04 |
| 30 | 0 % / 0 % | 0 % / **47 %** | 81 % / 80 % | 0,036 / 0,002 | 7,36 / 7,33 |
| 40 | 0 % / 0 % | 0 % / **28 %** | 78 % / 77 % | 0,045 / 0,002 | 7,93 / 7,88 |
| 50 | 0 % / 0 % | 0 % / 16 % | 76 % / 76 % | 0,054 / 0,002 | 8,91 / 8,86 |
| 60 | 0 % / 0 % | 0 % / 7 % | 74 % / 73 % | 0,065 / 0,003 | 9,46 / 9,40 |
| 80 | 0 % / 0 % | 0 % / 1 % | 69 % / 70 % | 0,090 / 0,005 | 10,63 / 10,49 |
| 100 | 0 % / 0 % | 0 % / 0 % | 64 % / 65 % | 0,128 / 0,008 | 11,01 / 10,78 |

### Lecture

- **Le guidage corrige le chevauchement, pas la structure.** Le chevauchement est divisé
  par 15 à 30 et les plans sans chevauchement passent de 4 % à 68 % à 20 salles, sans
  perte de diversité. Mais « arêtes OK » ne bouge pas.
- **La validité reste nulle avec les couloirs générés**, même en pass@16. Avec les
  couloirs recalculés à partir des salles, elle atteint 4 % à 20 salles (pass@16 :
  42 %), et 0 % au-delà. (Correctif du 23 décembre : la première version de cette
  section omettait ce mode.) Avec environ 25 arêtes par graphe à 20 salles et 81 %
  d'arêtes réalisables, il est improbable qu'un plan les ait toutes.
  Les arêtes manquantes sont surtout des salles reliées qui ne se font pas assez face,
  ou qui sont placées en diagonale. Un gradient local ne déplace pas une salle d'un côté
  de sa voisine à l'autre.
- **Minimiser l'énergie seule ne suffit pas non plus.** Une descente directe (Adam) sur
  les plans de `v1` à 20 salles reste bloquée vers E ≈ 2,6. Avec en plus l'arrondi des
  tailles avant une descente sur les positions, elle n'atteint que 24 plans valides sur
  320. C'est une réparation, à rapporter à part selon le protocole.
- **Pour la suite** : cette configuration est la référence que B2, B3 et le RL doivent
  battre. La récompense doit porter sur la structure, c'est-à-dire la part d'arêtes
  réalisables et la validité, et pas seulement sur le chevauchement que le guidage règle
  déjà. Les tailles entières sont un point à traiter : soit une sortie discrète, soit un
  terme d'intégralité en fin d'intégration.

## 9. Affinage dérivable (étape B3)

`dungeonflow.draft`, à la DRaFT-K :
- **Génération :** des plans sont générés en 50 pas d'Euler ; les k = 10 derniers pas
  gardent le graphe de calcul.
- **Récompense :** −énergie par élément, rétropropagée jusqu'aux poids. Les poids sont
  de 1 pour le chevauchement (marge 0,25), 30 pour l'écart et l'alignement, et 1 pour
  l'intégralité des tailles, sin²(π·s).
- **Pénalité :** l'écart quadratique de vitesse au modèle `v1` figé, le long des k pas,
  analogue d'une KL entre chemins.
- **Réglages :** Adam, lr 1e-5, lots de 32 graphes d'entraînement (10 à 40 salles),
  1 500 pas.

**Mise au point** (300 pas ; 64 graphes de validation de 40 salles ou moins ; « valides »
avec couloirs recalculés) :
- **Poids égaux :** en 20 pas, « arêtes OK » baisse de 81 % à 75 %. Le chevauchement
  vaut 2,2 par élément, contre 0,07 pour l'écart et 0,13 pour l'alignement :
  l'affinage sacrifie la structure pour le chevauchement.
- **Poids de structure 10 :** arêtes OK 91 %, valides 19 %.
- **Poids de structure 30 :** arêtes OK 94 %, valides 27 %. C'est la configuration
  retenue.
- **Gradient à travers les 50 pas :** arêtes OK 92 % et valides 17 %. Il s'éloigne plus
  du modèle de départ (perte de flow matching 0,84 contre 0,75), et il est beaucoup plus
  lent. Remonter jusqu'au début de la trajectoire n'aide pas.

**Jeu de test** (16 plans par graphe ; « valides » avec couloirs recalculés, les
couloirs générés ne passant presque jamais) :

| Salles | Edgar 60 s : valides | `v1` + guidage : valides / pass@16 | `v1` + DRaFT : valides / pass@4 / pass@16 | `v1` + DRaFT : arêtes OK | `v1` + DRaFT : sans chevauch. | Diversité `v1` / DRaFT |
|---|---|---|---|---|---|---|
| 20 | 100 % | 4 % / 42 % | **41 % / 83 % / 100 %** | 97 % | 50 % | 6,07 / 5,98 |
| 30 | 100 % | 0 % / 0 % | **22 % / 61 % / 94 %** | 97 % | 28 % | 7,36 / 7,32 |
| 40 | 98 % | 0 % / 0 % | **6 % / 23 % / 60 %** | 95 % | 10 % | 7,93 / 7,86 |
| 50 | 95 % | 0 % / 0 % | 1 % / 4 % / 16 % | 95 % | 2 % | 8,91 / 8,91 |
| 60 | 79 % | 0 % / 0 % | 0 % | 93 % | 0 % | 9,46 / 9,36 |
| 80 | 47 % | 0 % / 0 % | 0 % | 90 % | 0 % | 10,63 / 10,63 |
| 100 | 32 % | 0 % / 0 % | 0 % | 86 % | 0 % | 11,01 / 11,01 |

Temps par plan : identique à `v1`, de 20 ms à 20 salles à 316 ms à 100 salles.
Ajouter le guidage de B1 au modèle affiné **dégrade** le résultat. Le chevauchement
baisse, mais les arêtes OK tombent de 97 % à 90 %, et les plans valides de 41 % à 15 %
à 20 salles.

### Lecture

- **Premier résultat positif de l'affinage.** Le gradient à travers l'échantillonneur
  corrige la structure, ce que le guidage ne faisait pas. « Arêtes OK » passe de 83 % à
  97 % à 20 salles, et de 64 % à 86 % à 100 salles, bien au-delà des tailles
  d'affinage. Les plans valides passent de 0 % à 41 % à 20 salles, et pass@16 atteint
  100 %, sans perte de diversité.
- **Le verrou restant est le chevauchement, aux grandes tailles.** Les arêtes tiennent
  à 86-95 % au-delà de 40 salles, mais presque aucun plan n'est sans chevauchement. La
  validité stricte retombe donc à 0 % à partir de 60 salles. C'est exactement le
  terrain d'un apprentissage progressif en taille (B4).
- **Les couloirs générés ne sont presque jamais exacts** : pass@16 de 2 % à 20 salles,
  malgré le terme d'intégralité. La sortie continue suivie d'un arrondi est mal
  adaptée à des longueurs qui doivent égaler un espace au cas près. Deux pistes : des
  couloirs déduits des salles, comme ici, ou une sortie discrète de longueur.
- **Guidage et affinage ne se cumulent pas.** Le guidage pousse vers le minimum de
  l'énergie brute, où le chevauchement domine. Il défait l'équilibre structure /
  chevauchement que l'affinage a appris avec des poids différents.
- **Réponse à l'objection « la récompense est dérivable, pourquoi GRPO ? »** : DRaFT
  suffit dans la plage d'entraînement, mais il ne voit ni la validité après accrochage,
  ni les grandes tailles. B4 doit montrer un gain sur ces deux points.

## 10. Réentraînement filtré (étape B2)

- **Données :** 3 600 graphes neufs (seeds 300000 et 310000), 600 par taille de 10 à
  40 salles et 300 à 50 et 60 salles, donc au-delà des tailles d'Edgar.
- **Un tour :**
  - le modèle génère 16 plans par graphe ;
  - `filter_plans` garde les 2 meilleurs, classés par validité (couloirs recalculés),
    puis arêtes réalisables, puis −chevauchement, accrochés à la grille ;
  - on réentraîne en flow matching sur ces seuls 7 200 plans, 3 000 pas, lr 1e-4, en
    partant du modèle précédent (`train.py --init`).
- Deux tours ont été faits : `v1` → `b2_r1` → `b2_r2`.

**Ce que le filtre trouve** (tour 1, plans de `v1`) :

| Salles | 10 | 15 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|---|
| Valides parmi les générés | 16,5 % | 4,1 % | 0,5 % | 0 % | 0 % | 0 % | 0 % |
| Valides parmi les gardés | 83 % | 31 % | 4,2 % | 0,2 % | 0 % | 0 % | 0 % |
| Arêtes OK des gardés | 99,7 % | 98,4 % | 95,5 % | 91,6 % | 88,5 % | 85,9 % | 83,4 % |

Au tour 2, avec `b2_r1`, les plans valides générés passent à 6,1 % à 15 salles et
0,9 % à 20 salles.

**Jeu de test** (16 plans par graphe ; couloirs recalculés) :

| Salles | `v1` : valides / pass@16 | Filtré ×1 | Filtré ×2 | DRaFT (B3) | Arêtes OK `v1` / ×2 / DRaFT |
|---|---|---|---|---|---|
| 20 | 0 % / 4 % | 0 % / 6 % | 1 % / 20 % | **41 % / 100 %** | 83 / 86 / 97 % |
| 30 | 0 % / 0 % | 0 % / 0 % | 0 % / 0 % | **22 % / 94 %** | 81 / 82 / 97 % |
| 40 | 0 % / 0 % | 0 % / 0 % | 0 % / 0 % | **6 % / 60 %** | 78 / 78 / 95 % |
| 60 | 0 % / 0 % | 0 % / 0 % | 0 % / 0 % | 0 % | 74 / 71 / 93 % |
| 100 | 0 % / 0 % | 0 % / 0 % | 0 % / 0 % | 0 % | 64 / 57 / 86 % |

### Lecture

- **Le réentraînement filtré n'amorce que là où le modèle réussit déjà.** Des plans
  valides n'existent parmi les générés qu'à 10 et 15 salles, un peu à 20. Le gain s'y
  limite : pass@16 de 4 % à 20 % à 20 salles, et rien au-delà. La validation pendant
  l'entraînement (30 à 40 % de valides) était trompeuse : elle est dominée par les
  graphes de 10 et 15 salles.
- **Aux grandes tailles, il dégrade.** À 50 et 60 salles, les plans gardés sont les
  « moins mauvais », pas des plans corrects. Les apprendre fait baisser « arêtes OK »
  de 64 % à 57 % à 100 salles et augmente le chevauchement.
- **DRaFT domine nettement à coût comparable**, environ 35 min contre environ 1 h par
  tour. La différence tient au signal : un gradient dense sur chaque arête et chaque
  chevauchement, au lieu d'une sélection parmi 16 tirages.
- **Pour B4** : le signal binaire de validité est nul aux tailles où l'on veut
  progresser. Les avantages de GRPO seront donc nuls sans récompense graduée, ou sans
  apprentissage progressif commençant là où des plans valides existent. Il faut partir
  du modèle DRaFT, qui en produit jusqu'à 40-50 salles.

## 11. Flow-GRPO (étape B4)

- **Méthode** (`dungeonflow.grpo`) :
  - l'EDO est convertie en EDS de mêmes marginales, avec la dérive v − g²/2·(x − s·v)/(1 − s) et g² = a²(1 − s)/s ;
  - les transitions gaussiennes donnent la log-probabilité, moyennée par coordonnée ;
  - 8 plans par graphe forment un groupe, les avantages sont normalisés dans le groupe ;
  - ratio écrêté (PPO, 1e-3) et pénalité KL ‖μθ − μref‖²/2σ² ;
  - entraînement sur 10 pas tirés parmi les 50, jusqu'à s = 0,8.
- **Récompense, non dérivable** : validité après accrochage (couloirs recalculés),
  arêtes réalisables, −10 × chevauchement, et une part graduée de **salles libres**
  (salles sans aucun chevauchement, poids 2).
- **Tests** (`tests/test_grpo.py`) : l'EDS avec a = 0 redonne Euler, et les marginales
  sont préservées pour a de 0 à 1,2 sur une vitesse gaussienne exacte.
- **Problème jouet** (`grpo_toy.py`) : 8 gaussiennes en anneau, récompense 0/1 sur 3
  modes. La masse sur les modes récompensés passe de 35 % à 99,5 %, et les 3 modes
  restent présents (24 %, 58 %, 18 %).
- **Donjons, run final** : départ de `v1`, apprentissage progressif de 20 à 100 salles
  par pas de 10, avec 60 itérations par taille. Chaque itération tire une taille déjà
  vue dans la fenêtre [S − 20, S]. 16 graphes × 8 plans, lr 3e-5, environ 3 h 20.

![Flow-GRPO sur le problème jouet](figures/grpo_jouet.png)

**Diagnostics** (avant le run final) :

- **Départ du modèle DRaFT, à 40 salles** : la récompense baisse pour tous les lr
  testés (1e-4 à 1e-3), même avec max_s = 0,8 et 16 graphes.
- **Ce n'est pas un problème de signal.**
  - La variance intra-groupe vient bien du bruit de trajectoire : écart-type 0,32 avec
    x₀ partagé, contre 0,24 avec x₀ indépendants.
  - Test directionnel (pas fixe le long du gradient normalisé, nombres aléatoires
    communs) : + −0,007 ; − −0,059 ; avantages permutés −0,18. La direction est la
    bonne, mais tout pas dégrade : le modèle DRaFT est dans un optimum local de cette
    récompense. À 60 salles, aucun signal.
- **Départ de `v1`, à 50 salles, avec la récompense graduée** : signal net. Le pas
  dans le sens du gradient donne +0,11 / +0,24, le sens opposé −0,15 / −0,41, et les
  avantages permutés +0,05 / +0,08.
- **Qualité de l'EDS** : 20 pas avec a = 0,7 détruisent les plans (arêtes OK de 96 %
  à 62 %), alors que 50 pas avec a = 0,3 conservent 95 %.

**Jeu de test** (16 plans par graphe ; « valides » et pass@16 avec couloirs
recalculés ; `@30` désigne le checkpoint pris après l'étape à 30 salles) :

| Salles | Valides / pass@16 : `v1`, GRPO@30, GRPO, DRaFT | Sans chevauchement : `v1` / GRPO / DRaFT | Arêtes OK : `v1` / GRPO / DRaFT | Chevauchement : `v1` / GRPO / DRaFT |
|---|---|---|---|---|
| 20 | 0/4 · 3/30 · 2/34 · **41/100** % | 4 / 42 / 50 % | 83 / 85 / 97 % | 0,031 / 0,008 / 0,006 |
| 30 | 0/0 · 0/6 · 0/0 · **22/94** % | 0 / 19 / 28 % | 81 / 82 / 97 % | 0,036 / 0,010 / 0,007 |
| 40 | 0/0 · 0/0 · 0/0 · **6/60** % | 0 / 5 / 10 % | 78 / 79 / 95 % | 0,045 / 0,014 / 0,013 |
| 60 | 0 % partout | 0 / 0 / 0 % | 74 / 75 / 93 % | 0,065 / 0,025 / 0,024 |
| 100 | 0 % partout | 0 / 0 / 0 % | 64 / 68 / 86 % | 0,128 / 0,064 / 0,069 |

La diversité augmente légèrement avec GRPO : 12,1 contre 11,0 à 100 salles.

### Lecture

- **GRPO apprend ce que la récompense graduée mesure.**
  - Le chevauchement est divisé par 2 à 4 à toutes les tailles, jusqu'à 100 salles. À
    partir de 40 salles, il égale celui de DRaFT.
  - Sans contournement visible : arêtes OK légèrement en hausse, diversité en hausse,
    KL faible.
- **Il ne débloque pas la validité.**
  - pass@16 passe de 4 % à 34 % à 20 salles, à peu près le niveau du réentraînement
    filtré (20 %).
  - DRaFT reste loin devant : 41 % de valides et pass@16 de 100 %.
  - L'écart vient des arêtes : GRPO ne déplace presque pas « arêtes OK » (+2 à
    +4 points), car la récompense de validité est nulle presque partout.
- **Partir du modèle DRaFT ne marche pas** : sa récompense est localement maximale,
  et GRPO ne trouve pas de direction d'amélioration.
- **Coût** : environ 3 h 20 contre environ 35 min pour DRaFT. Le signal GRPO est
  un scalaire par plan, contre un gradient dense pour DRaFT.
- **Pour G1** :
  - sur ces récompenses, le RL sans gradient ne bat ni le gradient direct (DRaFT), ni
    le guidage seul pour le chevauchement ;
  - son seul avantage reste théorique : l'accès à des récompenses non dérivables ;
  - pour que cet argument porte, il faudrait une récompense non dérivable qui ne soit
    pas une version durcie des termes dérivables. La jouabilité ou un critère de
    gameplay en serait une.

## 12. Notes techniques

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

# Protocole figé, version 1 (Edgar : 49 min sur M1, 4 threads)
uv run python -m dungeonflow.protocol
edgar_gen/bin/Release/net8.0/edgar_gen protocol/test_graphs.jsonl protocol/edgar_60s.jsonl 2 60 4
uv run python -m dungeonflow.sample_plans runs/v0/last.pt runs/v0/plans_test.jsonl
uv run python -m dungeonflow.evaluate protocol/edgar_60s.jsonl runs/v0/plans_test.jsonl \
    --train data/plans_v0.jsonl --out runs/v0/eval_test.json

# Couloirs comme éléments (A3), sur le jeu de développement
uv run python -m dungeonflow.overfit data/bench.jsonl --corridors
uv run python -m dungeonflow.train data/plans_v0.jsonl --name v0c --corridors
uv run python -m dungeonflow.sample_plans runs/v0/last.pt runs/v0/plans_dev.jsonl --graphs protocol/dev_graphs.jsonl
uv run python -m dungeonflow.sample_plans runs/v0c/last.pt runs/v0c/plans_dev.jsonl --graphs protocol/dev_graphs.jsonl
uv run python -m dungeonflow.evaluate runs/v0/plans_dev.jsonl runs/v0c/plans_dev.jsonl \
    --graphs protocol/dev_graphs.jsonl --train data/plans_v0.jsonl --out runs/v0c/eval_dev.json
uv run python -m dungeonflow.plot_sizes runs/v0c/last.pt protocol/dev_graphs.jsonl paper/figures/plans_v0c_dev.png \
    --sizes 20 40 60 100 --per-size 2 --title "v0c (salles et couloirs), graphes de développement"

# Dataset et modèle v1 (A4)
uv run python -m dungeonflow.make_graphs data/graphs_v1.jsonl --count 10000 --seed 200000
edgar_gen/bin/Release/net8.0/edgar_gen data/graphs_v1.jsonl data/plans_v1.jsonl 5 5 4
uv run python -m dungeonflow.train data/plans_v1.jsonl --name v1 --corridors --steps 50000
# Guidage par gradient (B1)
uv run python -m dungeonflow.sample_plans runs/v1/last.pt runs/b1/plans_test.jsonl \
    --guide 10 --power 8 --margin 0.25 --name "v1+guidage"
uv run python -m dungeonflow.evaluate protocol/edgar_60s.jsonl runs/v1/plans_test.jsonl runs/b1/plans_test.jsonl \
    --out runs/b1/eval_test.json
# Affinage dérivable (B3)
uv run python -m dungeonflow.draft runs/v1/last.pt data/plans_v1.jsonl --name b3 --steps 1500 \
    --w-structure 30 --w-integer 1 --eval-every 250
uv run python -m dungeonflow.sample_plans runs/b3/last.pt runs/b3/plans_test.jsonl --name "v1+DRaFT"
uv run python -m dungeonflow.evaluate runs/v1/plans_test.jsonl runs/b1/plans_test.jsonl runs/b3/plans_test.jsonl \
    --out runs/b3/eval_test.json
# Réentraînement filtré (B2), un tour ; le second part de runs/b2_r1/last.pt
uv run python -m dungeonflow.make_graphs runs/b2/g_small.jsonl --count 3000 --seed 300000
uv run python -m dungeonflow.make_graphs runs/b2/g_large.jsonl --count 600 --sizes 50 60 --seed 310000
#   (concaténés dans runs/b2/graphs.jsonl, avec graph_id = seed)
uv run python -m dungeonflow.sample_plans runs/v1/last.pt runs/b2/r1_samples.jsonl --graphs runs/b2/graphs.jsonl
uv run python -m dungeonflow.filter_plans runs/b2/r1_samples.jsonl runs/b2/r1_kept.jsonl --keep 2
uv run python -m dungeonflow.train runs/b2/r1_kept.jsonl --init runs/v1/last.pt --name b2_r1 --steps 3000 --lr 1e-4
# Flow-GRPO (B4) : problème jouet, puis apprentissage progressif depuis v1
uv run python -m dungeonflow.grpo_toy paper/figures/grpo_jouet.png
uv run python -m dungeonflow.grpo runs/v1/last.pt --name b4 --sizes 20 30 40 50 60 70 80 90 100 \
    --iters 60 --graphs 16 --lr 3e-5 --w-free-frac 2 --mix 20 --pool 1000
uv run python -m dungeonflow.sample_plans runs/b4/last.pt runs/b4/plans_test.jsonl --name "v1+GRPO"
uv run python -m dungeonflow.evaluate runs/v1/plans_test.jsonl runs/b3/plans_test.jsonl runs/b4/plans_test.jsonl \
    --out runs/b4/eval_test.json
```

Les temps dépendent de la machine, et les échecs d'Edgar dépendent du délai et de la
charge de la machine.
