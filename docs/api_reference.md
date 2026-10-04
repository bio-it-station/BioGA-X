# API Reference

```{toctree}
:hidden:

api/biogax.BioGAXConfig
api/biogax.SequenceType
api/biogax.convert_to_pt
api/biogax.TorchModelWrapper
api/biogax.BaseModelWrapper
api/biogax.EvolutionEngine
api/biogax.EvolutionResult
api/biogax.plot_sequence_logo
api/biogax.plot_evolution_history
api/biogax.plot_pareto_scatter
api/biogax.plot_final_pareto_scatter
api/biogax.plot_motif_trajectory
api/biogax.plot_motif_distribution
api/biogax.plot_motif_positions
api/biogax.BiochemicalMotifAttractor
api/biogax.XAIGuidedCrossover
api/biogax.InFrameCrossover
api/biogax.StandardTwoPointCrossover
api/biogax.XAIGuidedMutator
api/biogax.SynonymousMutator
api/biogax.StandardMutator
api/biogax.BaseCrossover
api/biogax.BaseMutator
api/biogax.BackgroundMutations
api/biogax.get_synonymous_codons
api/biogax.translate_sequence
api/biogax.resolve_cds_boundaries
```

This page provides an overview of all modules, classes, and functions in the **BioGA-X** framework. Click on any component to view its dedicated documentation page.

---

## Configuration (`biogax.config`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.BioGAXConfig`](api/biogax.BioGAXConfig.md)
  - Central configuration dataclass for GA hyperparameters, multi-objective weights, motif attraction/protection, and RNA/CDS constraints.
* - [`biogax.SequenceType`](api/biogax.SequenceType.md)
  - Enum defining supported biological sequence types (`DNA`, `RNA`, `PROTEIN`).
```

---

## Model Conversion (`biogax.converter`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.convert_to_pt`](api/biogax.convert_to_pt.md)
  - Converts external models (`.pth`, `.h5`, `.onnx`) into architecture-independent TorchScript (`.pt`) models.
```

---

## Models & XAI Attribution (`biogax.models`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.TorchModelWrapper`](api/biogax.TorchModelWrapper.md)
  - PyTorch model adapter providing prediction and Integrated Gradients (XAI) feature attribution.
* - [`biogax.BaseModelWrapper`](api/biogax.BaseModelWrapper.md)
  - Abstract base class defining the required interface for custom model wrappers.
```

---

## Evolution Engine (`biogax.engine`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.EvolutionEngine`](api/biogax.EvolutionEngine.md)
  - Core NSGA-II engine executing directed evolution, multi-objective ranking, motif guidance, and RNA synonymous workflows.
* - [`biogax.EvolutionResult`](api/biogax.EvolutionResult.md)
  - Container dataclass storing best evolved sequences, generation trajectories (mean $\pm$ std, Top-K, motif stats), and Pareto fronts.
```

---

## Visualization Module (`biogax.visualization`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.plot_sequence_logo`](api/biogax.plot_sequence_logo.md)
  - Publication-ready Sequence Logo visualization aligned to reference sequences with ROI zooming.
* - [`biogax.plot_evolution_history`](api/biogax.plot_evolution_history.md)
  - Dual-axis convergence trajectory plot with optional shaded variation bands ($\pm\sigma$) for Top-K and population means.
* - [`biogax.plot_pareto_scatter`](api/biogax.plot_pareto_scatter.md)
  - Multi-objective Pareto trade-off scatter plot highlighting Top-K right-upper candidates (alias: `plot_final_pareto_scatter`).
* - [`biogax.plot_final_pareto_scatter`](api/biogax.plot_final_pareto_scatter.md)
  - Identical alias for [`plot_pareto_scatter`](api/biogax.plot_pareto_scatter.md).
* - [`biogax.plot_motif_trajectory`](api/biogax.plot_motif_trajectory.md)
  - Evolutionary trajectory plot for target motif presence rate (%) and average copy number across generations.
* - [`biogax.plot_motif_distribution`](api/biogax.plot_motif_distribution.md)
  - Dual-track positional motif distribution displaying full sequence overview and zoomed ROI hotspot focus (alias: `plot_motif_positions`).
* - [`biogax.plot_motif_positions`](api/biogax.plot_motif_positions.md)
  - Identical alias for [`plot_motif_distribution`](api/biogax.plot_motif_distribution.md).
```

---

## Genetic Operators (`biogax.operators`)

### Motif Operators

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.BiochemicalMotifAttractor`](api/biogax.BiochemicalMotifAttractor.md)
  - Biochemical substitution matrix (TRANS / BLOSUM62) guided operator for dynamic motif attraction and protection.
```

### Crossover Operators

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.XAIGuidedCrossover`](api/biogax.XAIGuidedCrossover.md)
  - Integrated Gradients attribution-guided crossover preserving critical functional motifs.
* - [`biogax.InFrameCrossover`](api/biogax.InFrameCrossover.md)
  - Reading frame-preserving crossover for RNA CDS regions avoiding frameshift mutations.
* - [`biogax.StandardTwoPointCrossover`](api/biogax.StandardTwoPointCrossover.md)
  - Classical uniform two-point genetic crossover operator.
* - [`biogax.BaseCrossover`](api/biogax.BaseCrossover.md)
  - Abstract base class for custom genetic crossover operators.
```

### Mutation Operators

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.XAIGuidedMutator`](api/biogax.XAIGuidedMutator.md)
  - Mutation operator biasing substitutions toward low-attribution (non-critical) sequence regions.
* - [`biogax.SynonymousMutator`](api/biogax.SynonymousMutator.md)
  - Strictly synonymous codon mutator for RNA CDS regions preserving translated amino acids.
* - [`biogax.StandardMutator`](api/biogax.StandardMutator.md)
  - Uniform point mutation operator applying random substitutions across unmasked positions.
* - [`biogax.BaseMutator`](api/biogax.BaseMutator.md)
  - Abstract base class for custom genetic mutation operators.
```

### Background Utilities & Sequence Tools

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.BackgroundMutations`](api/biogax.BackgroundMutations.md)
  - Utility applying background substitutions and indels to seed sequences for initial population generation.
* - [`biogax.get_synonymous_codons`](api/biogax.get_synonymous_codons.md)
  - Helper returning degenerate synonymous codons for any RNA triplet according to the standard genetic code.
* - [`biogax.translate_sequence`](api/biogax.translate_sequence.md)
  - In silico translation utility converting RNA CDS coding sequences into polypeptide amino acid strings.
* - [`biogax.resolve_cds_boundaries`](api/biogax.resolve_cds_boundaries.md)
  - Utility calculating effective CDS start and end indices and enforcing triplet reading frame alignment.
```
