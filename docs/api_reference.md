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
api/biogax.BaseCrossover
api/biogax.XAIGuidedCrossover
api/biogax.InFrameCrossover
api/biogax.StandardTwoPointCrossover
api/biogax.BaseMutator
api/biogax.XAIGuidedMutator
api/biogax.SynonymousMutator
api/biogax.StandardMutator
api/biogax.BiochemicalMotifAttractor
api/biogax.BackgroundMutations
api/biogax.get_synonymous_codons
api/biogax.translate_sequence
api/biogax.resolve_cds_boundaries
```

This page lists all public modules, classes, and functions in **BioGA-X**, organized in the order of a typical workflow: **Configure → Wrap Model → Evolve → Visualize** (plus low-level genetic operators and sequence utilities for custom extensions). Click any component to view its detailed parameters and usage examples.

---

## Configuration (`biogax.config`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.BioGAXConfig`](api/biogax.BioGAXConfig.md)
  - Central configuration dataclass for GA hyperparameters, multi-objective weights (`cnn_weight`, `sim_weight`), XAI guidance ratio (`xai_guided_p`), motif attraction/protection, and modality-specific rules (Protein, DNA, RNA/CDS).
* - [`biogax.SequenceType`](api/biogax.SequenceType.md)
  - Enum defining supported biological sequence types (`PROTEIN`, `DNA`, `RNA`).
```

---

## Models & XAI Attribution (`biogax.models`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.TorchModelWrapper`](api/biogax.TorchModelWrapper.md)
  - PyTorch model adapter that handles sequence encoding, batched fitness prediction, and Captum Integrated Gradients (XAI) attribution across Protein, DNA, and RNA sequences.
* - [`biogax.BaseModelWrapper`](api/biogax.BaseModelWrapper.md)
  - Abstract base class defining the interface for implementing custom model wrappers.
```

---

## Model Conversion (`biogax.converter`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.convert_to_pt`](api/biogax.convert_to_pt.md)
  - Converts external model checkpoints (TensorFlow/Keras `.h5`, `.onnx`, or PyTorch `.pth`) into standalone TorchScript (`.pt`) models ready for `TorchModelWrapper`.
```

---

## Evolution Engine (`biogax.engine`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.EvolutionEngine`](api/biogax.EvolutionEngine.md)
  - Core NSGA-II engine that runs directed evolution, multi-objective selection (model score vs. Needleman–Wunsch similarity), XAI-guided operators, and early stopping across Protein, DNA, and RNA workflows.
* - [`biogax.EvolutionResult`](api/biogax.EvolutionResult.md)
  - Result container storing the best evolved sequence, final population, Pareto fronts, and per-generation statistics (mean ± std, Top-K scores, and motif tracking).
```

---

## Visualization Module (`biogax.visualization`)

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.plot_sequence_logo`](api/biogax.plot_sequence_logo.md)
  - Publication-ready sequence logo aligned to a reference seed sequence, highlighting conserved residues vs. engineered mutations with optional region-of-interest (ROI) zooming.
* - [`biogax.plot_evolution_history`](api/biogax.plot_evolution_history.md)
  - Dual-axis convergence plot tracking model score and sequence similarity across generations with optional ±σ variation bands for Top-K and population averages.
* - [`biogax.plot_pareto_scatter`](api/biogax.plot_pareto_scatter.md)
  - Multi-objective Pareto scatter plot showing the trade-off between predicted activity and sequence similarity, highlighting Top-K candidates.
* - [`biogax.plot_final_pareto_scatter`](api/biogax.plot_final_pareto_scatter.md)
  - Alias for `plot_pareto_scatter`.
* - [`biogax.plot_motif_trajectory`](api/biogax.plot_motif_trajectory.md)
  - Tracks target motif presence rate (%) and average motif copy number per sequence across generations.
* - [`biogax.plot_motif_distribution`](api/biogax.plot_motif_distribution.md)
  - Dual-panel spatial map showing where target motifs appear across the full sequence (top) and within a zoomed region of interest (bottom).
* - [`biogax.plot_motif_positions`](api/biogax.plot_motif_positions.md)
  - Alias for `plot_motif_distribution`.
```

---

## Genetic Operators (`biogax.operators`)

### Crossover Operators

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.BaseCrossover`](api/biogax.BaseCrossover.md)
  - Abstract base class for building custom crossover operators.
* - [`biogax.XAIGuidedCrossover`](api/biogax.XAIGuidedCrossover.md)
  - Bidirectional repair crossover guided by Integrated Gradients, transferring high-attribution segments from a donor into lower-scoring regions of a receiver while respecting protection masks.
* - [`biogax.InFrameCrossover`](api/biogax.InFrameCrossover.md)
  - Reading-frame-preserving crossover for RNA coding sequences (CDS) that restricts cut points to codon boundaries to prevent frameshift mutations.
* - [`biogax.StandardTwoPointCrossover`](api/biogax.StandardTwoPointCrossover.md)
  - Standard uniform two-point crossover operator for stochastic exploration.
```

### Mutation Operators

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.BaseMutator`](api/biogax.BaseMutator.md)
  - Abstract base class for building custom mutation operators.
* - [`biogax.XAIGuidedMutator`](api/biogax.XAIGuidedMutator.md)
  - Attribution-guided mutator that concentrates mutations on low-importance (flexible) positions while protecting high-importance functional sites.
* - [`biogax.SynonymousMutator`](api/biogax.SynonymousMutator.md)
  - Strictly synonymous codon mutator for RNA CDS regions that tunes nucleotide usage while keeping the translated amino acid sequence 100% identical.
* - [`biogax.StandardMutator`](api/biogax.StandardMutator.md)
  - Uniform point mutation operator applying random substitutions across unmasked positions.
```

### Motif Operators

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.BiochemicalMotifAttractor`](api/biogax.BiochemicalMotifAttractor.md)
  - Scans sequences for near-match motif windows using biochemical substitution matrices (BLOSUM62 for Protein / TRANS for DNA & RNA), guides mutations to complete target motifs, and locks completed motifs into a protection mask.
```

### Background Utilities & Sequence Tools

```{list-table}
:widths: 35 65
:header-rows: 0

* - [`biogax.BackgroundMutations`](api/biogax.BackgroundMutations.md)
  - Applies random substitutions, shuffling, reversals, insertions, and deletions to a seed sequence to build a diverse initial population.
* - [`biogax.get_synonymous_codons`](api/biogax.get_synonymous_codons.md)
  - Returns all synonymous codons for a given RNA triplet according to the standard genetic code.
* - [`biogax.translate_sequence`](api/biogax.translate_sequence.md)
  - Translates an RNA coding sequence (CDS) into its corresponding amino acid sequence.
* - [`biogax.resolve_cds_boundaries`](api/biogax.resolve_cds_boundaries.md)
  - Resolves and validates `(cds_start, cds_end)` index boundaries based on sequence length and stop codon settings.
```
