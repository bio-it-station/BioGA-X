# API Reference

This page provides an overview of all modules, classes, and functions in the **BioGA-X** framework. Click on any component to view its dedicated documentation page.

---

## Configuration (`biogax.config`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.BioGAXConfig`](api/biogax.BioGAXConfig.md)
  - Central configuration dataclass for GA hyperparameters, multi-objective weights, and RNA/CDS constraints.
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

## Genetic Operators (`biogax.operators`)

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
  - Abstract base class for custom crossover strategies.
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
* - [`biogax.BackgroundMutations`](api/biogax.BackgroundMutations.md)
  - Static utility class providing baseline genetic operations and synonymous population seeding.
* - [`biogax.BaseMutator`](api/biogax.BaseMutator.md)
  - Abstract base class for custom mutation strategies.
```

### Codon & Translation Utilities

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.get_synonymous_codons`](api/biogax.get_synonymous_codons.md)
  - Returns synonymous alternative codons for a given triplet in DNA or RNA format.
* - [`biogax.translate_sequence`](api/biogax.translate_sequence.md)
  - Translates a nucleotide sequence from `cds_start` to `cds_end` into an amino acid sequence.
* - [`biogax.resolve_cds_boundaries`](api/biogax.resolve_cds_boundaries.md)
  - Resolves and validates `(cds_start, cds_end)` indices based on stop codon presence and sequence length.
```

---

## Evolution Engine (`biogax.engine`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.EvolutionEngine`](api/biogax.EvolutionEngine.md)
  - Core NSGA-II engine executing directed evolution, multi-objective ranking, and RNA synonymous workflows.
* - [`biogax.EvolutionResult`](api/biogax.EvolutionResult.md)
  - Container dataclass storing best evolved sequences, convergence trajectories, and Pareto fronts.
```

---

## Visualization Module (`biogax.visualization`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.plot_sequence_logo`](api/biogax.plot_sequence_logo.md)
  - Publication-ready Sequence Logo visualization aligned to reference sequences with ROI zooming.
* - [`biogax.plot_evolution_history`](api/biogax.plot_evolution_history.md)
  - Generation-by-generation dual-axis convergence plot for Top-K individuals.
* - [`biogax.plot_pareto_scatter`](api/biogax.plot_pareto_scatter.md)
  - Multi-objective Pareto trade-off scatter plot highlighting Top-K right-upper candidates.
```

```{toctree}
:hidden:
:maxdepth: 1

api/biogax.BioGAXConfig
api/biogax.SequenceType
api/biogax.convert_to_pt
api/biogax.TorchModelWrapper
api/biogax.BaseModelWrapper
api/biogax.XAIGuidedCrossover
api/biogax.InFrameCrossover
api/biogax.StandardTwoPointCrossover
api/biogax.BaseCrossover
api/biogax.XAIGuidedMutator
api/biogax.SynonymousMutator
api/biogax.StandardMutator
api/biogax.BackgroundMutations
api/biogax.BaseMutator
api/biogax.get_synonymous_codons
api/biogax.translate_sequence
api/biogax.resolve_cds_boundaries
api/biogax.EvolutionEngine
api/biogax.EvolutionResult
api/biogax.plot_sequence_logo
api/biogax.plot_evolution_history
api/biogax.plot_pareto_scatter
```
