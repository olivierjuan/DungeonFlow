// Squelette de l'article. Compiler avec : typst compile main.typ
// Les \todo en rouge marquent ce qui reste à rédiger.

#let todo(body) = text(fill: red)[[TODO: #body]]

#set document(title: "Beyond the Solver: Size Generalization of Graph-Conditioned Layout Flows with Verifiable Rewards")
#set page(margin: 2.5cm, numbering: "1")
#set text(font: "New Computer Modern", size: 11pt, lang: "en")
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.")
#show link: set text(fill: rgb("#1a4f8b"))

#align(center)[
  #text(size: 16pt, weight: "bold")[
    Beyond the Solver: Size Generalization of Graph-Conditioned \
    Layout Flows with Verifiable Rewards
  ] \
  #v(0.4em)
  #todo[titre provisoire]
  #v(0.8em)
  #todo[auteurs]
]

#v(1em)

#block(width: 100%, inset: (x: 2em))[
  *Abstract.* Graph-conditioned layout generators are trained on examples produced by
  designers or by search-based solvers, and both cap the size of the layouts they can
  provide. We study whether a flow-matching model trained on solver outputs of at most
  40 rooms can produce valid layouts two to three times larger, where the solver itself
  fails. Using procedurally generated dungeons as a fully controlled testbed, we show
  that the base model degrades gracefully beyond its training sizes #todo[chiffres finaux].
  We then compare inference-time guidance, differentiable reward fine-tuning and online
  reinforcement learning with verifiable, non-differentiable rewards for closing the gap.
  #todo[résultat principal]. Code, grammar and data are released.
]

= Introduction

#todo[rédiger]

- Learned layout generation from graphs: floorplans @nauata2020house @hu2020graph2plan
  @shabani2022housediffusion @hu2024gsdiff, indoor scenes @zhai2023commonscenes
  @lin2024instructscene, chip macros @lee2024chip.
- Training data comes from designers or solvers; solvers such as graph-based dungeon
  generators @ma2014game do not scale beyond a few dozen rooms.
- Question: can a generator trained on small instances go beyond its teacher? Size
  generalization is known to be hard for graph networks @yehudai2020local.
- Verifiable rewards are available for layouts: overlaps, adjacency, playability.
- Contributions: (1) a graph-conditioned flow model for dungeon layouts with corridors;
  (2) a study of its size extrapolation; (3) a controlled comparison of guidance,
  differentiable fine-tuning and Flow-GRPO; (4) open code and data.

= Related Work

*Graph-conditioned floorplans.* @nauata2020house @nauata2021house @hu2020graph2plan
@liu2022end @shabani2022housediffusion @hu2024gsdiff @zhang2024maskplan
@dupty2024constrained @lohani2026dplan. Benchmarks and evaluation: @wu2019rplan
@hosseini2022puzzlefusion @yang2026housebench. LLM floorplans with verifiable rewards:
@lara2026generative. #todo[rédiger]

*Layouts and scenes.* @inoue2023layoutdm @guerreiro2024layoutflow @paschalidou2021atiss
@tang2023diffuscene @zhai2023commonscenes @lin2024instructscene @he2023globalmapper
@he2024coho. #todo[rédiger]

*Procedural content generation.* Graph grammars and graph-based layout: @dormans2010adventures
@ma2014game @nepozitek_tiles. Learned PCG: @summerville2017procedural @volz2018evolving
@gutierrez2020generative @khalifa2020pcgrl @mao2024procedural. Diffusion for levels:
@dai2024single @schrum2025text. Distilling a constructive generator into a generative
model: @nie2024moonshine. #todo[rédiger]

*Graph-conditioned placement and combinatorial optimization.* @lee2024chip
@zhou2026eggplacer @mirhoseini2020chip @sun2023difusco @zhao2024disco @kool2018attention
@hu2026where @xu2022geodiff. #todo[positionnement central face à ChipDiffusion : guidage contre RL]

*Reward fine-tuning of diffusion and flow models.* RL: @black2023training @fan2023dpok
@shao2024deepseekmath @liu2025flow @xue2025dancegrpo. Differentiable rewards:
@clark2023directly @prabhudesai2023aligning. Sharpening versus unlocking: @zhang2026does.
#todo[rédiger]

= Method

== Mission graphs

#todo[grammaire : extension, branches, boucles, paires clé/porte ; invariants : planarité,
degré au plus 4, jouabilité]

== Layout representation

#todo[une salle et un couloir par token, boîte $(x, y, w, h)$, normalisation]

== Graph-conditioned velocity field

Graph transformer with shortest-path attention biases @ying2021transformers and adaLN
time conditioning. #todo[détails]

== Flow matching

Conditional flow matching @lipman2022flow @liu2022flow @albergo2022building @tong2023improving:

$ L = EE_(t, x_0, x_1) norm(v_theta(x_t, t, G) - (x_1 - x_0))^2, quad
  x_t = (1 - t) x_0 + t x_1. $

== Going beyond the training sizes

#todo[guidage, filtrage puis réentraînement, affinage dérivable, Flow-GRPO ; récompenses
dérivables et non dérivables ; apprentissage progressif en taille]

= Experimental Setup

#todo[jeux de test figés de 20 à 100 salles, métriques, références, budgets de temps d'Edgar]

= Results

== Size extrapolation of the base model

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (right, center, center, center, center),
    stroke: (x: none, y: 0.5pt),
    table.hline(),
    [*Rooms*], [*Model overlap*], [*Model clean*], [*Solver success*], [*Solver median time*],
    table.hline(stroke: 0.5pt),
    [20], [0.016], [39%], [100%], [0.02 s],
    [30], [0.022], [19%], [97%], [0.05 s],
    [40], [0.033], [6%], [100%], [0.17 s],
    [50], [0.042], [0%], [77%], [1.3 s],
    [60], [0.061], [0%], [60%], [2.2 s],
    [80], [0.087], [0%], [47%], [10 s (timeout)],
    table.hline(),
  ),
  caption: [Preliminary results (single run, raw layouts, no repair). "Clean": less than 1%
  of the area overlaps. #todo[à remplacer par les résultats finaux]],
) <tab-sizes>

#figure(
  image("figures/plans_v0_20-80_salles.png", width: 100%),
  caption: [Raw layouts from the base model, trained up to 40 rooms, for unseen graphs of
  20 to 80 rooms. Overlaps in red. #todo[légendes en anglais dans la figure]],
) <fig-sizes>

== Closing the gap

#todo[comparaison des mécanismes]

== Sharpening or unlocking?

#todo[pass\@k par taille, d'après @zhang2026does]

== Second domain: floorplans

#todo[RPLAN ou MagicPlan, comparaison avec @shabani2022housediffusion]

= Limitations

#todo[rédiger]

= Conclusion

#todo[rédiger]

#bibliography("references.bib", style: "ieee")
