# Distiller puis dépasser un solveur de placement

20 décembre 2026

## Idée générale

On distille un solveur de placement dans un modèle de flow, puis on le dépasse par RL
avec une mesure de qualité vérifiable, en qualité comme en taille. La question de
recherche :

> Un modèle entraîné sur les sorties d'un solveur limité en taille ou en qualité
> peut-il produire de meilleurs résultats que lui, et à des tailles où il échoue ?
> Quel mécanisme y parvient le mieux ?

La méthode tient en trois étapes :

1. **Distiller.** Le solveur produit des exemples à volonté. Un modèle de flow matching
   apprend à générer des placements conditionnés par l'entrée (un graphe, une image).
2. **Mesurer.** Une récompense vérifiable note chaque placement : chevauchements,
   couverture, contraintes respectées. Une partie de ces critères n'est pas dérivable.
3. **Dépasser.** On affine le modèle sur cette récompense, et on compare quatre
   mécanismes : le guidage par gradient à l'échantillonnage, le réentraînement sur les
   meilleurs plans filtrés, l'affinage par rétropropagation d'une récompense dérivable,
   et Flow-GRPO, du RL en ligne qui accepte des récompenses non dérivables.

Le modèle généré est aussi plus rapide que le solveur : une génération en une passe,
au lieu d'une optimisation itérative.

## Point de départ : les donjons

Au-delà de 40 salles, Edgar décroche (47 % de réussite à 80 salles), tandis que le
modèle produit toujours un plan, avec un chevauchement qui monte de 1,6 % à 8,7 %. Le
modèle est entraîné sur 4 842 plans d'Edgar, de 10 à 40 salles ; la comparaison porte
sur 30 graphes neufs par taille, en plans bruts sans réparation.

| Salles | Modèle : chevauchement | Modèle : plans propres (< 1 %) | Edgar : réussite (10 s max) | Edgar : temps médian |
| --- | --- | --- | --- | --- |
| 20 | 1,6 % | 39 % | 100 % | 0,02 s |
| 30 | 2,2 % | 19 % | 97 % | 0,05 s |
| 40 | 3,3 % | 6 % | 100 % | 0,17 s |
| 50 | 4,2 % | 0 % | 77 % | 1,3 s |
| 60 | 6,1 % | 0 % | 60 % | 2,2 s |
| 80 | 8,7 % | 0 % | 47 % | 10 s (délai atteint) |

Le modèle génère un plan en moins de 0,1 s seul, et en 6 à 40 ms par plan en lot de 30.
Quand Edgar réussit, son plan n'a aucun chevauchement. Les chevauchements du modèle sont
surtout de fines lamelles entre salles voisines : il place les salles reliées trop près
(écart de 3,5 cases contre environ 4 chez Edgar). Sa qualité baisse progressivement avec
la taille, sans effondrement : c'est la marge visée par l'affinage.

Détails et commandes de reproduction : `resultats_preliminaires.md`. Figure :
`figures/plans_v0_20-80_salles.png`.

## Mosaïques classiques par graph cuts

Les mosaïques classiques ont exactement la structure des donjons : placer des éléments
sans chevauchement, sous contraintes géométriques, avec un solveur coûteux comme
professeur. Le professeur serait l'algorithme de Liu, Veksler et Juan
([EMMCVPR 2007](https://www.csd.uwo.ca/~oveksler/Papers/emmcvpr125.pdf), puis
[Computer Graphics Forum 2010](https://www.csd.uwo.ca/~oveksler/Papers/cgf_1752.pdf)) :
des tuiles sans chevauchement, alignées sur les contours de l'image, d'orientation
variant doucement, en nombre non fixé, par minimisation d'une énergie globale par graph
cuts.

| | Donjons | Mosaïques |
| --- | --- | --- |
| Professeur | Edgar (recuit simulé) | Algorithme par graph cuts |
| Condition | Graphe de mission | Image et champ de directions |
| Élément généré | Salle (x, y, largeur, hauteur) | Tuile (x, y, θ), éventuellement sa couleur |
| Validité | Pas de chevauchement, salles reliées adjacentes | Pas de chevauchement, couverture, tuiles qui ne traversent pas les contours |
| Qualité | Compacité, écart entre salles reliées | Alignement sur les directions, régularité des joints, interstices |
| Passage à l'échelle | Plus de salles | Plus de tuiles, images plus grandes |

### Ce qui change par rapport aux donjons

- **Des milliers d'éléments** au lieu de 40. L'attention globale, quadratique en nombre
  d'éléments, ne passe plus. Les interactions entre tuiles sont locales : une attention
  limitée aux voisines spatiales est naturelle, et rend plausible d'entraîner sur de
  petites zones puis de générer sur de grandes images.
- **Un nombre de tuiles libre**, que le modèle doit choisir : une variable discrète
  « présente ou absente » par emplacement, comme la sortie discrète de HouseDiffusion,
  ou une initialisation dont la densité suit l'image.
- **Une orientation circulaire.** Pour des tuiles carrées, la symétrie d'un quart de
  tour suggère de représenter (cos 4θ, sin 4θ) plutôt que θ.
- **Une condition en image** : un encodeur d'image (CNN ou ViT), avec une attention
  croisée depuis les tuiles.

### Pourquoi le RL pourrait dépasser les graph cuts

- **Récompense égale à l'énergie du professeur** : le modèle affiné pourrait trouver de
  meilleurs minima que l'expansion par graph cuts, qui n'offre qu'une borne
  d'approximation. Mesure nette : énergie du professeur contre énergie de l'élève, sur
  les mêmes images.
- **Récompense différente** (critères absents de l'énergie, ou difficiles à y
  exprimer) : l'élève peut devenir meilleur selon cette mesure. Plusieurs critères ne
  sont pas dérivables (une tuile qui traverse un contour, le chevauchement exact de
  polygones), ce qui justifie GRPO plutôt que le guidage.
- **Vitesse** : une passe au lieu d'une optimisation itérative.

### Existant

Une recherche rapide n'a trouvé aucune génération de mosaïques classiques par diffusion
ou flow. Les travaux les plus proches : [TilinGNN](https://arxiv.org/pdf/2007.02278)
(2020), un GNN autosupervisé qui place des tuiles avec des pertes contre chevauchements
et trous ; des photomosaïques apprises par relaxation continue du choix des tuiles ;
[GANosaic](https://arxiv.org/pdf/1712.00269) (2017), des mosaïques de textures par GAN.

## Autres applications

La méthode s'applique là où l'on trouve trois ingrédients : un solveur ou une
heuristique qui produit de bons exemples, mais lentement ou jusqu'à une certaine
taille ; une mesure de qualité vérifiable, idéalement en partie non dérivable ; une
sortie structurée en ensemble d'éléments conditionnée par une entrée (graphe, image,
contour).

| Domaine | Professeur | Récompense vérifiable | Intérêt |
| --- | --- | --- | --- |
| Imbrication 2D (découpe de tissu, de tôle, de cuir) | Heuristiques, PLNE | Taux d'utilisation de la matière, aucun chevauchement exact (non dérivable) | Fort enjeu industriel, problème NP-difficile, instances de toutes tailles |
| Placement d'étiquettes sur une carte | Recuit simulé, PLNE | Étiquettes sans recouvrement, proches de leur point, lisibles | Problème classique de cartographie, des milliers d'éléments |
| Dessin de graphes | Stress, méthodes de forces, minimisation des croisements | Nombre de croisements (non dérivable) | Vitrine idéale pour GRPO ; [XFlow](https://arxiv.org/pdf/2611.35511) (2026) apprend déjà des positions de départ par flow matching, sans RL |
| Distribution d'éléments (pointillisme, bruit bleu, textures d'éléments) | Lloyd, transport optimal | Mesures spectrales, couverture, régularité | Très proche des mosaïques, même code |
| Placement de composants (macros de puces, cartes électroniques) | Placeurs analytiques | Longueur de fils, congestion, thermique | Porteur, mais déjà occupé par [ChipDiffusion](https://arxiv.org/abs/2407.12282) |
| Parc éolien | Optimiseurs avec modèle de sillage | Énergie produite selon un simulateur | Récompense donnée par un simulateur |
| Puzzles et niveaux (Sokoban, etc.) | Générateur et solveur | Solvabilité et difficulté vérifiées par le solveur | Prolonge directement les donjons |

Plus loin, mais plausibles : l'agencement de mobilier (règles d'ergonomie et de
circulation), les plans urbains (parcelles, bâtiments, règles d'urbanisme), et la
robotique (distiller un planificateur de trajectoires, avec l'absence de collision comme
récompense).

La méthode convient mal dans trois cas : un professeur déjà rapide et optimal, qui ne
laisse rien à gagner ; une qualité purement esthétique, sans mesure vérifiable, que le
RL contournerait ; et les domaines très occupés (conformations de molécules, voyageur de
commerce), où la concurrence et les références à battre sont lourdes.

L'état de l'art de ces domaines n'a pas été vérifié, sauf pour les puces et le dessin
de graphes.

## Domaines retenus pour l'article

Avec un cadre général, l'article a besoin de trois domaines qui testent chacun autre
chose :

| Domaine | Ce qu'il teste | Professeur |
| --- | --- | --- |
| Donjons | Condition par graphe, passage à l'échelle en nombre de salles | Edgar |
| Mosaïques | Condition par image, des milliers d'éléments | Notre propre algorithme par graph cuts |
| Imbrication 2D ou dessin de graphes | Un problème d'optimisation reconnu, des bancs d'essai publics, une récompense non dérivable | À choisir |

Le trio donjons, mosaïques et un problème d'optimisation est plus cohérent que donjons
et plans d'habitation : on contrôle deux professeurs sur trois, et l'on génère des
données à volonté, à partir de n'importe quel graphe ou de n'importe quelle image.
L'imbrication apporte la valeur pratique, le dessin de graphes la vitrine la plus nette
pour GRPO.

Le concurrent principal reste [ChipDiffusion](https://arxiv.org/abs/2407.12282)
(ICML 2025) : même problème de placement conditionné par un graphe, données
synthétiques, et un guidage à l'échantillonnage défendu explicitement à la place du RL.
L'article doit comparer guidage et RL, et montrer quand le RL devient nécessaire.

**Cibles** : une conférence de graphisme ou de vision (Eurographics, Pacific Graphics,
SIGGRAPH Asia) pour la version à trois domaines ; IEEE CoG ou AIIDE pour une version
donjons seule. Les dates limites restent à vérifier.

## Prochaines étapes

- [ ] Retrouver l'implémentation des mosaïques par graph cuts (code de la thèse de
      Yu Liu, ou le nôtre), ou planifier sa réimplémentation avec une bibliothèque
      d'expansion alpha : c'est elle qui fixe le calendrier du deuxième domaine.
- [ ] Choisir le troisième domaine (imbrication 2D ou dessin de graphes), après une
      recherche ciblée qui vérifie que personne n'a déjà fait « distillation puis RL »
      sur ce problème.
- [ ] Donjons : figer le protocole et les jeux de test (20 à 100 salles), ajouter les
      couloirs comme éléments, générer 10 000 graphes.
- [ ] Donjons : mesurer le guidage par gradient, puis Flow-GRPO avec apprentissage
      progressif en taille.
- [ ] Compléter la revue de littérature : généralisation en longueur des transformers,
      mosaïques apprises, état de l'art du troisième domaine.

**Questions ouvertes**

- Pour les mosaïques, la récompense doit-elle être l'énergie des graph cuts elle-même,
  ou une mesure de qualité distincte ? La première donne la comparaison la plus nette,
  la seconde le gain le plus visible.
- Comment le modèle choisit-il le nombre de tuiles : variable discrète par emplacement,
  ou initialisation guidée par la densité ?
- Le RL débloque-t-il vraiment de nouvelles tailles, ou rend-il seulement plus
  fréquents des résultats que le modèle produisait déjà parfois ? À mesurer par pass@k
  avant et après, selon [Zhang et al. 2026](https://arxiv.org/pdf/2611.33316).

## Sources

- [Simulating Classic Mosaics with Graph Cuts](https://www.csd.uwo.ca/~oveksler/Papers/emmcvpr125.pdf),
  Liu, Veksler et Juan, EMMCVPR 2007
- [Generating Classic Mosaics with Graph Cuts](https://www.csd.uwo.ca/~oveksler/Papers/cgf_1752.pdf),
  Computer Graphics Forum 2010
  ([Eurographics Digital Library](https://diglib.eg.org/items/845229fb-f348-4144-9deb-c280d1c0ab19))
- [Thèse de Yu Liu](https://ir.lib.uwo.ca/etd/293), Western University ;
  [Animated Classic Mosaics from Video](https://www.csd.uwo.ca/~oveksler/Papers/AniMosaic.pdf)
- [TilinGNN: Learning to Tile with Self-Supervised Graph Neural Network](https://arxiv.org/pdf/2007.02278)
- [GANosaic: Mosaic Creation with Generative Texture Manifolds](https://arxiv.org/pdf/1712.00269)
- [Chip Placement with Diffusion Models](https://arxiv.org/abs/2407.12282) (ChipDiffusion, ICML 2025)
- [Learning Where to Start: Flow Matching for Graph Layout Crossing Minimization](https://arxiv.org/pdf/2611.35511) (XFlow)
- [Flow-GRPO: Training Flow Matching Models via Online RL](https://arxiv.org/abs/2505.05470)
- [What Does RL Post-Training Teach Text-to-Image Models?](https://arxiv.org/pdf/2611.33316)
- [HouseDiffusion](https://arxiv.org/abs/2211.13287)
- [Edgar-DotNet](https://github.com/OndrejNepozitek/Edgar-DotNet), et
  [Ma et al. 2014, Game Level Layout from Design Specification](https://hal-univ-tlse3.archives-ouvertes.fr/INRIA/hal-00927311)

La bibliographie complète, 70 références commentées, est dans `bibliographie.md`.
