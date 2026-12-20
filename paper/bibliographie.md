# Bibliographie

État au 20 décembre 2026. Les clés renvoient à `references.bib`, généré depuis l'API
d'arXiv : titres, auteurs et années y sont exacts. Les annotations s'appuient sur les
résumés, pas sur une lecture complète des articles. Les entrées marquées « À VÉRIFIER »
dans le `.bib` sont citées de mémoire.

## Synthèse pour le positionnement

**Question visée.** Un modèle de flow, conditionné par un graphe et entraîné sur les
sorties d'un solveur limité à environ 40 salles, peut-il produire des plans valides
2 à 3 fois plus grands grâce à des récompenses vérifiables ? Quel mécanisme
(guidage, affinage dérivable, GRPO) comble le mieux l'écart ?

**Ce que la littérature couvre déjà**

- Les plans conditionnés par un graphe, dans les plans d'habitation : de
  `nauata2020house` à `shabani2022housediffusion` et `hu2024gsdiff`. Toujours à taille
  fixe ou dans la plage d'entraînement, et sans RL.
- Le RL à récompenses vérifiables pour les plans d'habitation, mais avec un LLM
  (`lara2026generative`).
- Le RL en ligne pour les modèles de flow, sur des images (`liu2025flow`,
  `xue2025dancegrpo`).
- La distillation d'un générateur procédural en modèle génératif (`nie2024moonshine`),
  ce qui ressemble beaucoup à notre apprentissage sur Edgar.

**Ce que nous n'avons pas trouvé**

- Aucune génération de plans de donjons par diffusion ou flow conditionnée par un
  graphe : les travaux de diffusion en PCG portent surtout sur des niveaux de Mario en
  tuiles.
- Aucun travail sur la généralisation en taille d'un générateur de plans par RL.

La recherche n'est pas exhaustive : quelques requêtes ciblées et une lecture des
résumés. Il faut la compléter avant de revendiquer une nouveauté.

**Les quatre articles qu'un relecteur opposera**

1. `shabani2022housediffusion` : la référence directe, avec portes comme éléments et
   sortie discrète pour l'alignement exact. Il faut au minimum gérer les jonctions
   comme lui.
2. `lee2024chip` : le plus proche par la méthode. Placement conditionné par un graphe,
   entraînement sur des **données synthétiques**, placement sans réentraînement de
   circuits nouveaux, et **guidage à l'échantillonnage à la place du RL**, explicitement
   présenté comme supérieur. Notre article doit donc comparer guidage et RL, et
   expliquer quand le RL devient nécessaire (récompenses non dérivables).
3. `liu2025flow` : la méthode de RL que nous adapterions.
4. `ma2014game` : l'algorithme derrière Edgar, donc le solveur de référence.

**Une analyse à reprendre** : `zhang2026does` distingue le RL qui « aiguise » (rendre
fréquent ce que le modèle de base produisait déjà parfois) du RL qui « débloque »
(produire ce qu'il ne produisait jamais), en mesurant le pass@k avant et après. Appliqué
à chaque taille de donjon, cela dirait si le RL débloque vraiment les grandes tailles.

## 1. Plans d'habitation conditionnés par un graphe

| Clé | Apport | Pertinence |
|---|---|---|
| `nauata2020house` | House-GAN : GAN relationnel, la contrainte est encodée dans la structure du réseau | Formulation d'origine du problème |
| `nauata2021house` | House-GAN++ : raffinement itératif du plan | Référence classique dans les tableaux |
| `hu2020graph2plan` | Graph2Plan : plan à partir d'un graphe et d'un contour, par boîtes puis masques | Référence classique |
| `liu2022end` | Plans vectoriels conditionnés par graphe : GCN puis transformer autorégressif, raffinement en plusieurs passes | Autre approche vectorielle |
| `shabani2022housediffusion` | **HouseDiffusion** : diffusion sur les coins des pièces et des portes, attention masquée par le graphe, sortie continue et discrète | **Référence directe** |
| `hu2024gsdiff` | GSDiff : génère jonctions de murs et segments ; vise explicitement les défauts géométriques (désalignements, chevauchements, interstices) | Même défaut que le nôtre, autre solution |
| `zhang2024maskplan` | MaskPLAN : autoencodeur masqué, complète un plan partiel | Génération à partir d'entrées partielles |
| `dupty2024constrained` | Graphe de facteurs avec quatre variables par pièce (une par mur) | Contraintes fines entre murs voisins |
| `hosseini2022puzzlefusion` | PuzzleFusion : assemblage de pièces par diffusion ; publie le jeu MagicPlan (environ 98 000 logements) | Second domaine possible, données accessibles |
| `xiong2026tlc` | TLC-Plan : VQ-VAE à deux niveaux, boîtes puis polygones | Génération hiérarchique |
| `klimenko2026hypergraphformer` | Plans comme hypergraphes générés par un LLM, test hors distribution | Généralisation hors distribution |
| `lara2026generative` | LLM affiné puis **RL à récompenses vérifiables** ; récompense nulle si plan invalide ou chevauchant | Le plus proche par la récompense |
| `lohani2026dplan` | DPLAN : plan à partir de portes requises et d'interdictions d'adjacence, sans chevauchement | Formulation proche de la nôtre |
| `singh2026floorsight` | Génération du graphe de pièces sous contraintes vérifiables | Équivalent de notre grammaire |
| `yang2026housebench` | Benchmark de rationalité : pièces inaccessibles, critères géométriques et topologiques | Inspirer nos métriques de validité |
| `jiang2026rethinking` | Évaluation par la syntaxe spatiale (graphes d'accès) | Métriques d'architecture |
| `luo2024dstruct2design` | Données et benchmark avec contraintes numériques | Pour un second domaine |
| `wu2019rplan` | Jeu de données RPLAN | Benchmark de HouseDiffusion |

## 2. Mise en page générale et scènes 3D

| Clé | Apport | Pertinence |
|---|---|---|
| `inoue2023layoutdm` | LayoutDM : diffusion discrète pour la mise en page | Variante discrète |
| `guerreiro2024layoutflow` | **LayoutFlow** : flow matching pour la mise en page | Le plus proche en flow matching |
| `paschalidou2021atiss` | ATISS : scènes d'intérieur autorégressives | Référence pour les scènes |
| `tang2023diffuscene` | DiffuScene : diffusion sur les objets d'une scène | Scènes par diffusion |
| `zhai2023commonscenes` | CommonScenes : scène 3D à partir d'un graphe de scène | Conditionnement par graphe |
| `lin2024instructscene` | InstructScene : a priori de graphe sémantique, puis décodeur de mise en page | Deux étapes, comme grammaire puis flow |
| `zhai2024echoscene` | EchoScene : diffusion sur graphe de scène | Comparaison des précédents |
| `he2023globalmapper` | GlobalMapper : bâtiments d'un îlot urbain par graphe | Autre domaine de placement |
| `he2024coho` | COHO : villes entières, graphe hiérarchique | **Passage à l'échelle par hiérarchie** |
| `niu2025controllable` | Plans urbains 3D à grande échelle | Grande échelle |

## 3. Génération de niveaux et de donjons

| Clé | Apport | Pertinence |
|---|---|---|
| `ma2014game` | Plans à partir d'un graphe de connectivité : espaces de configuration, décomposition en chaînes, recuit simulé | **Algorithme derrière Edgar** |
| `nepozitek_tiles` | Adaptation de Ma et al. aux cartes en tuiles | Base d'Edgar |
| `dormans2010adventures` | Grammaires de missions et d'espaces | Origine de notre grammaire |
| `gutierrez2020generative` | Donjons de Zelda : grammaire de graphe pour la disposition, GAN pour les salles ; note qu'un GAN gère mal les tailles arbitraires | Même découpage graphe/contenu ; argument pour notre approche |
| `summerville2017procedural` | Panorama de la génération procédurale par apprentissage | Contexte |
| `volz2018evolving` | Niveaux de Mario dans l'espace latent d'un GAN | Référence classique |
| `khalifa2020pcgrl` | PCGRL : un agent de RL modifie un niveau | RL en génération procédurale, autre formulation |
| `dai2024single` | Diffusion de niveaux à partir d'un seul exemple | Diffusion en génération procédurale |
| `nie2024moonshine` | **Distille un générateur constructif** en modèle de diffusion contrôlable par texte | Très proche de notre apprentissage sur Edgar |
| `schrum2025text` | Diffusion conditionnée par texte pour Mario | État récent |
| `mao2024procedural` | Panorama de l'IA générative en génération procédurale | Contexte |
| `po2026multigen` | Plans de niveau qui conditionnent un moteur de jeu par diffusion | Autre usage des plans |

## 4. Placement et optimisation combinatoire conditionnés par un graphe

| Clé | Apport | Pertinence |
|---|---|---|
| `lee2024chip` | **ChipDiffusion** : placement de macros par diffusion, données synthétiques, guidage plutôt que RL | **Analogue méthodologique le plus proche** |
| `zhou2026eggplacer` | Suite de ChipDiffusion : guidage par énergie (placeur analytique, thermique) | Guidage par énergie |
| `mirhoseini2020chip` | Placement de puces par RL | La référence RL que ChipDiffusion critique |
| `sun2023difusco` | DIFUSCO : diffusion sur graphe pour TSP et ensemble indépendant maximal | Diffusion et optimisation combinatoire |
| `zhao2024disco` | DISCO : diviser pour régner, généralise à des tailles jamais vues | **Généralisation en taille** |
| `kool2018attention` | Problèmes de tournées par attention et RL | Généralisation en taille, en tournées |
| `hu2026where` | Flow matching pour dessiner des graphes, graph transformer équivariant | Même architecture, autre problème |
| `xu2022geodiff` | Conformations moléculaires : coordonnées conditionnées par un graphe | Le même problème en chimie |

## 5. Généralisation en taille

| Clé | Apport |
|---|---|
| `yehudai2020local` | Les GNN échouent sur les grands graphes quand la structure locale change avec la taille ; deux remèdes proposés |
| `zhao2024disco` | Voir section 4 |

À compléter : la généralisation en longueur des transformers.

## 6. Flow matching et graphes

| Clé | Apport |
|---|---|
| `lipman2022flow` | Flow matching |
| `liu2022flow` | Rectified flow |
| `albergo2022building` | Interpolants stochastiques |
| `tong2023improving` | Flow matching conditionnel, couplage par transport optimal (`torchcfm`) |
| `gat2024discrete`, `campbell2024generative` | Flow matching discret |
| `ying2021transformers` | Graphormer : biais d'attention selon la distance (**notre architecture actuelle**) |
| `hussain2021global` | EGT : canaux d'arêtes mis à jour par l'attention (piste pour les couloirs) |
| `rampasek2022recipe` | GraphGPS |
| `vignac2022digress` | DiGress : diffusion discrète de graphes |
| `qin2024defog` | DeFoG : flow matching discret de graphes |
| `eijkelboom2024variational` | CatFlow : flow matching variationnel de graphes |

## 7. Affinage par récompense de la diffusion et du flow

| Clé | Apport | Famille |
|---|---|---|
| `black2023training` | DDPO : la diffusion vue comme un processus de décision markovien | RL, récompense quelconque |
| `fan2023dpok` | DPOK : idem, avec pénalité KL | RL |
| `liu2025flow` | **Flow-GRPO** : EDO convertie en EDS, moins de pas à l'entraînement | RL, notre méthode |
| `xue2025dancegrpo` | DanceGRPO : GRPO pour l'image et la vidéo | RL |
| `shao2024deepseekmath` | Introduit GRPO | RL |
| `clark2023directly` | DRaFT : rétropropagation de la récompense dans l'échantillonneur | Gradient, récompense dérivable |
| `prabhudesai2023aligning` | AlignProp : idem | Gradient |
| `zhang2026does` | Le RL aiguise-t-il ou débloque-t-il ? Mesure par pass@k | **Analyse à reprendre** |
| `lin2026fine` | GRPO pour la diffusion moléculaire sous contraintes | RL hors images |
