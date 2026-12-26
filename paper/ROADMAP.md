# Plan de l'article

État au 20 décembre 2026. Ce document fixe la question, le protocole et surtout les
étapes suivantes, dans l'ordre. Le contexte et les pistes sont dans
`pistes_de_recherche.md`, les résultats obtenus dans `resultats_preliminaires.md`, la
littérature dans `bibliographie.md`.

## La question

> Un modèle de flow, entraîné sur les sorties d'un solveur de placement, peut-il le
> dépasser en qualité et en taille, grâce à des récompenses vérifiables ? Quel
> mécanisme y parvient le mieux : guidage par gradient, affinage par récompense
> dérivable, ou RL en ligne (Flow-GRPO) ?

Trois domaines, qui testent chacun autre chose :

| Domaine | Condition | Ce qu'il teste | Professeur |
|---|---|---|---|
| Donjons | Graphe de mission | Passage à l'échelle en nombre de salles | Edgar (d'après Ma et al. 2014) |
| Mosaïques classiques | Image et champ de directions | Milliers d'éléments, qualité au-delà du professeur | Notre algorithme par graph cuts (Liu, Veksler, Juan) |
| Imbrication 2D ou dessin de graphes | Contour ou graphe | Problème d'optimisation reconnu, récompense non dérivable | À choisir à l'étape A5 |

## Questions de recherche

1. **Extrapolation.** Comment le modèle distillé se dégrade-t-il au-delà des tailles
   vues à l'entraînement ?
2. **Qualité.** L'élève affiné fait-il mieux que le professeur, selon la mesure du
   professeur lui-même (par exemple l'énergie des graph cuts) ?
3. **Mécanisme.** Lequel comble le mieux l'écart : guidage, réentraînement sur les
   meilleurs plans filtrés, affinage dérivable, ou Flow-GRPO avec des récompenses non
   dérivables ?
4. **Aiguiser ou débloquer.** Le RL rend-il seulement plus fréquents des résultats que
   le modèle produisait déjà parfois, ou en produit-il de nouveaux ? Mesure par pass@k
   avant et après, d'après `zhang2026does`.

## Objections attendues des relecteurs

| Objection | Réponse prévue | Étape |
|---|---|---|
| « ChipDiffusion montre que le guidage suffit, pourquoi du RL ? » | Comparer guidage et RL ; le RL se justifie par les récompenses non dérivables | B1, B4 |
| « Le solveur réussirait avec plus de temps. » | Comparer à budget de temps égal (10 s et 60 s par plan pour Edgar) | A2 |
| « Pourquoi pas un algorithme classique qui passe à l'échelle ? » | Référence par recuit simulé ou par forces, et mesures de variété et de vitesse | B5 |
| « HouseDiffusion gère les jonctions, pas vous. » | Couloirs comme éléments, validité des jonctions mesurée | A3 |
| « Le résultat ne vaut que pour un domaine. » | Trois domaines aux conditions différentes | C, D |
| « Vos résultats sont réparés après coup. » | Résultats avec et sans réparation | A2 |

## Les étapes suivantes

### Comment choisir le modèle

- **Opus 5.5** : ce qui demande du jugement ou dont les erreurs sont silencieuses. En
  apprentissage automatique, un signe inversé ou un masque erroné laisse la perte
  descendre tout en produisant de mauvais résultats. Cela couvre la définition des
  métriques, l'architecture, le RL, les choix de recherche et la rédaction.
- **Sonnet 5.5** : l'implémentation bien spécifiée, les scripts, les figures, les
  intégrations, les lancements qui peuvent demander de petites corrections.
- **Haiku 5.5** : le mécanique : commits, lancement d'un script existant, mise en
  forme, renommages.
- **Effort** : `medium` par défaut ; `high` pour ce qui est marqué comme tel (RL,
  métriques, reproduction d'un algorithme publié, débogage d'un entraînement qui ne
  converge pas).
- **Vous** : les décisions qui vous reviennent et ce que vous seul pouvez fournir.

Changer de modèle : `/model`. Changer d'effort : `/effort`.

### Vue d'ensemble

| # | Étape | Modèle | Effort | Dépend de |
|---|---|---|---|---|
| A0 ✅ | Committer `paper/` et l'état actuel | Haiku | low | |
| A1 ✅ | Installer LaTeX et compiler `main.tex` | Sonnet | low | A0 |
| A2 ✅ | Figer le protocole, les jeux de test et les métriques | **Opus** | **high** | A0 |
| A3 ✅ | Couloirs comme éléments du modèle | Opus | medium | A2 |
| A4 ✅ | Dataset de 10 000 graphes, entraînement `v1` | Sonnet | low | A3 |
| A5 | Revue de littérature : troisième domaine, mosaïques, généralisation en longueur | **Opus** | **high** | |
| C0 | Retrouver le code des mosaïques par graph cuts | **Vous** | | |
| B1 ✅ | Guidage par gradient à l'échantillonnage | Opus | medium | A4 |
| B2 ✅ | Réentraînement sur les meilleurs plans filtrés | Sonnet | medium | A4 |
| B3 ✅ | Affinage dérivable (type DRaFT) | **Opus** | **high** | A4 |
| B4 ✅ | Flow-GRPO avec apprentissage progressif en taille | **Opus** | **high** | B1 |
| B5 | Évaluation complète des donjons, pass@k, figures | Sonnet, puis Opus pour l'analyse | medium | B1 à B4 |
| G1 | **Point de décision** : le RL apporte-t-il quelque chose ? | **Vous**, avec Opus | | B5 |
| C1 | Professeur des mosaïques : reprise ou réimplémentation | **Opus** | **high** | C0 |
| C2 | Données des mosaïques | Sonnet | medium | C1 |
| C3 | Modèle des mosaïques : attention locale, nombre de tuiles, orientation | **Opus** | **high** | C2, A4 |
| C4 | Récompenses des mosaïques | Opus | medium | C1 |
| C5 | Distillation et affinage des mosaïques | Sonnet, revue par Opus | medium | C3, C4, G1 |
| D1 | Choisir le troisième domaine | **Vous**, avec Opus | | A5, G1 |
| D2 | Professeur et banc d'essai du troisième domaine | Sonnet | medium | D1 |
| D3 | Distillation et affinage du troisième domaine | Sonnet, revue par Opus | medium | D2 |
| E1 | Figures et tableaux finaux | Sonnet | medium | B5, C5, D3 |
| E2 | Rédaction | **Opus**, puis vous | **high** | E1 |
| E3 | Relecture : chiffres, références, compilation | Sonnet | medium | E2 |

**Ordre** : A0 à A4 d'abord, car tout le reste en dépend. A5 et C0 peuvent démarrer
tout de suite, en parallèle. Puis la phase B sur les donjons, jusqu'au point de
décision G1. Les phases C et D ne lancent leur affinage qu'après G1, pour ne pas
reproduire trois fois une méthode qui ne fonctionnerait pas. La rédaction vient en
dernier.

### Phase A : consolider

**A0. Committer l'état actuel** · Haiku, effort low
- Objectif : committer `paper/` sur la branche `squelette`, sans les liens symboliques
  `bksz18wof.output` et `scratchpad`.
- Critère de fin : `git status` propre, hors fichiers ignorés.

**A1. Compiler l'article** · Sonnet, effort low
- Objectif : installer `tectonic` (Homebrew), compiler `main.tex`, corriger les erreurs.
- Livrable : `main.pdf` qui compile sans erreur, références résolues.
- À noter : `main.tex` est encore centré sur les donjons et les plans d'habitation ;
  sa mise à jour se fait en E2, pas ici.

**A2. Figer le protocole** · Opus, effort high
- Objectif : rendre tous les résultats futurs comparables entre méthodes et domaines.
- Livrable :
  - jeux de test figés de 20 à 100 salles, seeds disjointes de l'entraînement,
    enregistrés dans le dépôt ;
  - accrochage à la grille, puis **validité** : aucun chevauchement, salles reliées
    adjacentes ou jointes par leur couloir ;
  - **diversité** (distance moyenne entre plans d'un même graphe) et **nouveauté**
    (distance au plan d'entraînement le plus proche) ;
  - **pass@k** par taille ;
  - un script d'évaluation unique, qui sort un tableau par méthode ;
  - Edgar mesuré à 10 s et à 60 s par plan.
- Critère de fin : tests unitaires des métriques ; les plans d'Edgar obtiennent 100 % de
  validité.
- Pourquoi Opus : ces définitions conditionnent toutes les conclusions de l'article.
- **Fait** (21 décembre 2026) : `protocol/` (jeux de test et de développement, plans
  d'Edgar à 60 s, définitions dans `protocol/README.md`), `sample_plans.py`,
  `evaluate.py`, `tests/test_protocol.py`. Tous les plans d'Edgar sont valides.
- **Constat** : avec ce critère strict, `v0` ne produit **aucun** plan valide, même à
  20 salles. 38 à 59 % des paires de salles reliées ne peuvent pas être jointes par un
  couloir droit. Diversité et nouveauté sont au niveau d'Edgar. Détails dans
  `resultats_preliminaires.md`, section 5.
- **Écarts au plan initial** :
  - Edgar donne 2 plans par graphe, pas plus, pour tenir en 49 minutes.
  - Le résultat à 10 s est tiré du passage à 60 s, ce qui est légitime parce qu'Edgar
    est déterministe à seed fixée.
  - Deux mesures graduées sont ajoutées, « sans chevauch. » et « arêtes OK », parce que
    la validité vaut 0 % pour `v0`.
  - Un jeu de développement est ajouté pour les réglages.

**A3. Couloirs comme éléments** · Opus, effort medium
- Objectif : faire comme HouseDiffusion avec ses portes. Chaque couloir devient un
  token entre ses deux salles, avec un nouveau type et ses relations.
- Livrable : chargement des couloirs depuis les données d'Edgar (déjà présents),
  relations mises à jour, tests d'équivariance et de padding toujours verts.
- Critère de fin : nouveau test de surapprentissage à moins de 0,1 case d'erreur
  moyenne.
- Priorité relevée par A2 : sans couloirs, le modèle n'apprend pas l'alignement qu'ils
  imposent, et aucun plan n'est valide. Évaluer le résultat par `evaluate.py` sur
  `protocol/dev_graphs.jsonl`.
- **Fait** (21 décembre 2026) : option `--corridors` dans `train`, `overfit`,
  `sample_plans` et `plot_sizes`. Le graphe est subdivisé salle–couloir–salle, les
  relations vont jusqu'à 10 sauts, et le type « couloir » s'ajoute. Les tests
  d'équivariance et de padding passent. Le test de surapprentissage obtient 0,055 case
  d'erreur moyenne (maximum 0,087). Le modèle `v0c` est entraîné avec les réglages de
  `v0`.
- **Constat** (jeu de développement, section 6 de `resultats_preliminaires.md`) :
  - « Arêtes OK » gagne 6 à 11 points à toutes les tailles (73 % contre 62 % à 20 salles).
  - Le chevauchement entre salles double (0,034 contre 0,017) et la validité reste à
    0 %. Le verrou est désormais le chevauchement.
  - Les couloirs prédits ont la bonne forme, mais leur longueur est souvent fausse
    d'une case : 32 % sont exacts et 66 % à une case près, à 20 salles.
  - Le temps par plan est multiplié par 1,4 à 2,3.
- **Pour la suite** : A4 entraîne `v1` avec `--corridors`. L'énergie de B1 ajoute la
  cohérence entre la longueur d'un couloir et l'espace entre ses salles.

**A4. Dataset et entraînement `v1`** · Sonnet, effort low
- Objectif : 10 000 graphes × 5 plans (environ 1 h d'Edgar sur 4 threads), puis un
  entraînement plus long que `v0`, avec `--corridors` (conclusion de A3).
- **Fait** (21 décembre 2026) : 50 000 plans, `v1` à 50 000 pas ; arêtes OK de 64 à 84 %
  (+11 à +17 points sur `v0c`), validité toujours 0 %, chevauchement en baisse de 10 à
  20 % seulement. Section 7 de `resultats_preliminaires.md`.
- Livrable : `runs/v1`, suivi dans TensorBoard, évalué par le script de A2.
- Critère de fin : perte de validation stabilisée, résultats ajoutés à
  `resultats_preliminaires.md`.
- Si l'entraînement plafonne : repasser sur Opus pour diagnostiquer avant de changer
  l'architecture.

**A5. Revue de littérature ciblée** · Opus, effort high
- Objectif : vérifier la nouveauté avant d'investir dans les phases C et D.
- Livrable, dans `bibliographie.md` :
  - état de l'art de l'imbrication 2D et du dessin de graphes, et une recommandation
    pour D1 ;
  - mosaïques et placement d'éléments appris ;
  - généralisation en longueur des transformers ;
  - nouvelles entrées vérifiées par l'API d'arXiv.
- Critère de fin : pour chaque domaine, une réponse argumentée à « quelqu'un a-t-il
  déjà fait distillation puis RL sur ce problème ? ».

**C0. Retrouver le code des mosaïques** · Vous
- Ce que seul vous pouvez faire : retrouver l'implémentation par graph cuts (votre code,
  celui de la thèse de Yu Liu), ou contacter vos co-auteurs.
- Fixe le calendrier de la phase C : une réimplémentation coûte nettement plus cher.

### Phase B : les mécanismes, sur les donjons

**B1. Guidage par gradient** · Opus, effort medium
- Objectif : à chaque pas d'Euler, corriger la vitesse par le gradient d'une énergie
  (chevauchement et écart entre salles reliées) évaluée sur le plan final estimé
  `x̂₁ = x_t + (1 − t)·v`.
- Livrable : option dans `flow.py`, balayage du poids `λ(t)`, résultats par taille.
- Critère de fin : la meilleure configuration est mesurée de 20 à 100 salles. C'est la
  référence que le RL doit battre.
- **Fait** (22 décembre 2026) : `flow.energy` (cinq termes) et options `--guide`,
  `--power`, `--margin` et `--clip` de `sample_plans`. Configuration retenue : λ = 10,
  p = 8, marge 0,25.
- **Constat** (jeu de test, section 8 de `resultats_preliminaires.md`) :
  - Le chevauchement est divisé par 15 à 30, et 68 % des plans sont sans chevauchement à
    20 salles, contre 4 %.
  - « Arêtes OK » est inchangé, entre 81 % et 65 %. La validité est nulle avec les
    couloirs générés. Avec les couloirs recalculés, elle vaut 4 % à 20 salles
    (pass@16 : 42 %), puis 0 %.
  - Le guidage règle le local, pas la structure. La récompense du RL doit donc viser les
    arêtes et la validité.

**B2. Réentraînement filtré** · Sonnet, effort medium
- Objectif : générer, garder les meilleurs plans selon la récompense, réentraîner, à
  plusieurs tailles.
- Critère de fin : résultats par taille, au même format que B1.
- **Fait** (24 décembre 2026) : `filter_plans.py` et `train.py --init`. Deux tours sur
  3 600 graphes de 10 à 60 salles, 16 plans générés, 2 gardés par graphe.
- **Constat** (jeu de test, section 10 de `resultats_preliminaires.md`) :
  - Seul gain : pass@16 de 4 % à 20 % à 20 salles. Rien au-delà, et une dégradation à
    100 salles (arêtes OK de 64 % à 57 %).
  - Le filtre n'amorce que là où des plans valides existent déjà.
  - DRaFT (B3) domine nettement.
  - Pour B4 : partir du modèle DRaFT, avec une récompense graduée ou un apprentissage
    progressif.

**B3. Affinage dérivable** · Opus, effort high
- Objectif : rétropropager la récompense dérivable à travers les derniers pas de
  l'échantillonneur, comme DRaFT-K, avec une pénalité KL.
- Critère de fin : résultats par taille. C'est la réponse à l'objection « la récompense
  est dérivable, pourquoi GRPO ? ».
- **Fait** (23 décembre 2026) : `dungeonflow.draft`. Gradient à travers les 10
  derniers pas, poids de structure 30, intégralité des tailles, pénalité d'écart de
  vitesse à `v1`, 1 500 pas en environ 35 min.
- **Constat** (jeu de test, section 9 de `resultats_preliminaires.md`), avec les
  couloirs recalculés :
  - Valides : 41 % à 20 salles (pass@16 : 100 %), 22 % à 30, 6 % à 40, 0 % à partir de
    60.
  - « Arêtes OK » de 97 % à 86 % de 20 à 100 salles, diversité intacte.
  - Les couloirs générés ne passent presque jamais.
  - Le guidage de B1 ajouté au modèle affiné dégrade le résultat.
- **Pour B4** :
  - récompense non dérivable : la validité après accrochage ;
  - apprentissage progressif en taille ;
  - couloirs déduits des salles, ou longueur discrète.

**B4. Flow-GRPO** · Opus, effort high
- Objectif : conversion de l'EDO en EDS, probabilités des transitions gaussiennes,
  groupes de plans par graphe, avantages normalisés, ratio écrêté, pénalité KL,
  apprentissage progressif 40 → 50 → 60 → 80 → 100 salles.
- Récompenses : les termes dérivables plus au moins une récompense **non dérivable**
  (validité après accrochage, jouabilité vérifiée par BFS).
- Critère de fin : d'abord sur un problème jouet en 2D, où l'effet attendu est connu ;
  puis résultats par taille, sans contournement visible de la récompense (diversité
  surveillée).
- Pourquoi Opus et high : c'est la partie la plus délicate, et ses erreurs sont
  silencieuses.
- **Fait** (26 décembre 2026) : `dungeonflow.grpo` et `grpo_toy.py`, avec des tests
  sur la préservation des marginales de l'EDS.
  - Problème jouet réussi : de 35 % à 99,5 % de masse sur les modes récompensés, sans
    perte de mode.
  - Run final depuis `v1`, de 20 à 100 salles avec mélange des tailles, récompense
    graduée « salles libres », environ 3 h 20.
- **Constat** (section 11 de `resultats_preliminaires.md`) :
  - Le chevauchement est divisé par 2 à 4 jusqu'à 100 salles, au niveau de DRaFT, sans
    contournement visible de la récompense.
  - La validité n'est pas débloquée : pass@16 de 4 % à 34 % à 20 salles, 0 % au-delà
    de 30. DRaFT reste loin devant.
  - Partir de DRaFT échoue : sa récompense est localement maximale, ce que confirme un
    test directionnel.
  - Pour G1 : sur ces récompenses, le RL sans gradient ne bat pas le gradient direct.
    Il faut une récompense non dérivable qui ne soit pas une version durcie des termes
    dérivables, par exemple la jouabilité.

**B5. Évaluation complète des donjons** · Sonnet pour les calculs et les figures, Opus
pour l'analyse, effort medium
- Livrable : tableau de toutes les méthodes par taille, courbes de validité, pass@k
  avant et après affinage, références classiques, temps.

**G1. Point de décision** · Vous, avec Opus
- Si le RL bat le guidage aux grandes tailles : continuer tel quel.
- Si le guidage suffit : l'article devient une comparaison, où le RL ne garde l'avantage
  que pour les récompenses non dérivables.
- Si rien ne dépasse le modèle de base : publier l'analyse « aiguiser ou débloquer »,
  ou revoir le périmètre avant d'engager C et D.

### Phase C : les mosaïques

**C1. Professeur** · Opus, effort high
- Objectif : reprendre votre code, ou réimplémenter la méthode de l'article (énergie et
  expansion par graph cuts, par exemple avec PyMaxflow).
- Critère de fin : résultats visuellement conformes aux figures de l'article de 2010 sur
  quelques images, et énergie finale enregistrée pour chaque mosaïque.

**C2. Données** · Sonnet, effort medium
- Objectif : un jeu d'images à la licence compatible avec une publication, et les
  mosaïques du professeur sur des crops de plusieurs tailles.

**C3. Modèle** · Opus, effort high
- Objectif : tuiles en tokens `(x, y, cos 4θ, sin 4θ)`, encodeur d'image avec attention
  croisée, attention locale entre tuiles voisines, gestion du nombre de tuiles.
- Critère de fin : test de surapprentissage réussi sur quelques images.

**C4. Récompenses** · Opus, effort medium
- Objectif : l'énergie du professeur, plus des critères non dérivables (tuiles qui
  traversent un contour, chevauchement exact).

**C5. Distillation et affinage** · Sonnet, revue par Opus, effort medium
- Objectif : la méthode retenue à G1, appliquée aux mosaïques.
- Critère de fin : énergie de l'élève comparée à celle du professeur, sur les mêmes
  images (question de recherche 2).

### Phase D : le troisième domaine

**D1. Choix** · Vous, avec Opus, d'après A5.
**D2. Professeur et banc d'essai** · Sonnet, effort medium.
**D3. Distillation et affinage** · Sonnet, revue par Opus, effort medium.

### Phase E : rédaction

**E1. Figures et tableaux** · Sonnet, effort medium.
**E2. Rédaction** · Opus, effort high, puis vous : mettre `main.tex` à jour (titre,
résumé, trois domaines), rédiger, positionner face à ChipDiffusion et HouseDiffusion.
**E3. Relecture** · Sonnet, effort medium : chaque chiffre de l'article retrouvé dans
les journaux d'expériences, références vérifiées, compilation propre.

## Hors du périmètre (pour l'instant)

- **EGT et représentation par paires** : seulement si le modèle de base plafonne.
- **Hiérarchie de zones** : autre façon de passer à l'échelle, pour un second article ou
  pour le jeu.
- **Plans d'habitation** : HouseDiffusion reste la référence pour les jonctions, mais ce
  n'est plus un domaine de l'article.
- **Réparation géométrique** : utile au jeu ; dans l'article, une ligne « avec
  réparation » seulement.

## Cibles de publication

- **Trois domaines** : une conférence de graphisme ou de vision (Eurographics, Pacific
  Graphics, SIGGRAPH Asia).
- **Donjons seuls**, en repli : IEEE CoG ou AIIDE.

Les dates limites restent à vérifier : elles fixeront le calendrier.

## Risques

- **Le RL n'apporte rien aux grandes tailles**, ou seulement en aiguisant : résultat
  négatif publiable s'il est bien mesuré (question 4, point de décision G1).
- **Le guidage suffit** : l'article devient une comparaison, comme ChipDiffusion.
- **Contournement de la récompense** : combiner les termes, surveiller la diversité.
- **Reproduction des mosaïques** : coûteuse si le code d'origine est perdu (C0).
- **Concurrence** : le domaine bouge vite ; relancer une veille arXiv avant E2.
