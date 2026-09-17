# API Reference

Detailed parameter documentation, class signatures, and usage examples for all modules in the **BioGA-X** framework.

---

## Table of Contents

1. [Config Module (`biogax.config`)](#1-config-module-biogaxconfig)
   - [`BioGAXConfig` (Dataclass)](#biogaxconfig)
   - [`SequenceType` (Enum)](#sequencetype)
2. [Converter Module (`biogax.converter`)](#2-converter-module-biogaxconverter)
   - [`convert_to_pt`](#convert_to_pt)
3. [Models Module (`biogax.models`)](#3-models-module-biogaxmodels)
   - [`TorchModelWrapper`](#torchmodelwrapper)
   - [`BaseModelWrapper` (Abstract Base Class)](#basemodelwrapper)
4. [Operators Module (`biogax.operators`)](#4-operators-module-biogaxoperators)
   - [Crossover Operators](#crossover-operators)
   - [Mutation Operators](#mutation-operators)
   - [Codon and Translation Utilities](#codon-and-translation-utilities)
5. [Engine Module (`biogax.engine`)](#5-engine-module-biogaxengine)
   - [`EvolutionEngine`](#evolutionengine)
   - [`EvolutionResult` (Dataclass)](#evolutionresult)
6. [Visualization Module (`biogax.visualization`)](#6-visualization-module-biogaxvisualization)
   - [`plot_sequence_logo`](#plot_sequence_logo)
   - [`plot_evolution_history`](#plot_evolution_history)
   - [`plot_pareto_scatter`](#plot_pareto_scatter)

---

## 1. Config Module (`biogax.config`)

### `BioGAXConfig`
Central configuration dataclass managing all genetic algorithm hyperparameters, sequence specifications, multi-objective weights, RNA/CDS constraints, XAI settings, and hardware options.

#### Parameters

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `seq_type` | `SequenceType` | Optional | `SequenceType.PROTEIN` | Type of biological sequence (`DNA`, `RNA`, or `PROTEIN`). Automatically determines the vocabulary alphabet. |
| `max_seq_len` | `int` | Optional | `100` | Maximum sequence length for input padding / one-hot matrix representation. |
| `target_class` | `int` | Optional | `1` | Target class output index in the model prediction to maximize. |
| `num_classes` | `int` | Optional | `2` | Total number of classes predicted by the model. |
| `pop_size` | `int` | Optional | `100` | Genetic algorithm population size per generation. |
| `n_gen` | `int` | Optional | `100` | Maximum number of evolution generations. |
| `base_mut_prob` | `float` | Optional | `0.05` | Base mutation probability for unmasked residue positions. |
| `align_mode` | `str` | Optional | `"left"` | Sequence alignment anchor mode (`"left"` or `"right"`). |
| `allow_indels` | `bool` | Optional | `False` | Whether to permit insertions and deletions in background mutations. |
| `top_k` | `int` | Optional | `20` | Number of elite individuals tracked for calculating population convergence and early stopping. |
| `growth_threshold` | `float` | Optional | `0.001` | Minimum fitness improvement required across generations to reset stagnation counter. |
| `no_growth_limit` | `int` | Optional | `3` | Maximum consecutive stagnant generations allowed before early stopping triggers. |
| `cnn_weight` | `float` | Optional | `0.5` | Weight for deep learning model score in multi-objective Pareto evaluation and best individual selection. |
| `sim_weight` | `float` | Optional | `0.5` | Weight for sequence similarity (Needleman–Wunsch) in multi-objective Pareto evaluation and selection. |
| `cds_start` | `Optional[int]` | Optional | `None` | 0-indexed start position of the coding sequence (CDS) within the sequence (e.g. index of AUG/ATG). If `None`, sequence evolves without reading frame constraints. |
| `cds_end` | `Optional[int]` | Optional | `None` | Exclusive end position of the CDS. If `None`, dynamically calculated based on sequence length and `has_stop_codon`. |
| `has_stop_codon` | `bool` | Optional | `False` | Whether the sequence/CDS terminates with a stop codon. If `True`, the terminal 3 nucleotides are automatically protected from mutation and crossover. |
| `is_synonymous` | `bool` | Optional | `True` | Whether to strictly enforce synonymous codon mutations in the CDS when `seq_type == SequenceType.RNA` and `cds_start` is specified. |
| `ig_steps` | `int` | Optional | `30` | Number of Riemann integral approximation steps for Captum Integrated Gradients (IG). |
| `xai_guided_p` | `float` | Optional | `0.5` | Probability of applying XAI-guided operators vs. standard genetic operators. |
| `device` | `str` | Optional | `"cuda"` | Hardware compute device (`"cuda"` or `"cpu"`). |

#### Properties
- **`alphabet`** (`List[str]`): Returns the token vocabulary list according to `seq_type` (e.g. 4 bases for DNA/RNA or 20 standard amino acids for PROTEIN).
- **`normalized_weights`** (`Tuple[float, float]`): Returns `(w_cnn, w_sim)` normalized so that $w_{\text{cnn}} + w_{\text{sim}} = 1.0$. If $cnn\_weight + sim\_weight \le 0$, defaults to `(0.5, 0.5)`.

#### Code Examples

##### Standard DNA/Protein Optimization
```python
from biogax import BioGAXConfig, SequenceType

config = BioGAXConfig(
    seq_type=SequenceType.PROTEIN,
    max_seq_len=150,
    pop_size=100,
    n_gen=80,
    target_class=1,
    top_k=20,
    cnn_weight=0.7,
    sim_weight=0.3,
    xai_guided_p=0.6,
    device="cuda"
)
print("Normalized weights (CNN, Sim):", config.normalized_weights)  # (0.7, 0.3)
```

##### RNA Synonymous Evolution Configuration
```python
from biogax import BioGAXConfig, SequenceType

# Configure for mRNA with 5' UTR (pos 0..12) and CDS (pos 12..42 ending with stop codon)
config = BioGAXConfig(
    seq_type=SequenceType.RNA,
    max_seq_len=42,
    cds_start=12,
    cds_end=42,
    has_stop_codon=True,       # Locks stop codon from mutation
    is_synonymous=True,        # Enforces synonymous codon mutations in CDS
    cnn_weight=0.6,
    sim_weight=0.4,
    device="cuda"
)
```

---

### `SequenceType`
Enum defining supported biological sequence categories:
- `SequenceType.DNA` (`"DNA"`): Uses alphabet `['A', 'C', 'G', 'T']`
- `SequenceType.RNA` (`"RNA"`): Uses alphabet `['A', 'C', 'G', 'U']` (or `['A', 'C', 'G', 'T']` representation)
- `SequenceType.PROTEIN` (`"PROTEIN"`): Uses the 20 standard amino acid single-letter codes

---

## 2. Converter Module (`biogax.converter`)

### `convert_to_pt`
Utility to convert pre-trained deep learning models from various formats (`.pth`, `.pt`, `.h5`, TensorFlow SavedModel, or `.onnx`) into a self-contained, architecture-independent TorchScript (`.pt`) file.

```python
convert_to_pt(
    input_path: str,
    output_path: str = "converted_model.pt",
    config: object = None,
    input_shape: tuple = None,
    dtype: torch.dtype = torch.float32,
    is_token_input: bool = None,
    vocab_size: int = None,
) -> str
```

#### Parameters

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `input_path` | `str` | **Required** | N/A | Path to the source model file (`.pth`, `.pt`, `.h5`, `.onnx`) or SavedModel directory. |
| `output_path` | `str` | Optional | `"converted_model.pt"` | Path where the output TorchScript (`.pt`) model will be saved. |
| `config` | `BioGAXConfig` | Optional | `None` | Optional configuration object from which `input_shape` and `vocab_size` can be inferred automatically. |
| `input_shape` | `tuple` | Optional | `(1, 3, 224, 224)` | Input tensor shape used for tracing PyTorch (`.pth`) models. (TensorFlow / ONNX models detect shapes automatically). |
| `dtype` | `torch.dtype` | Optional | `torch.float32` | Input tensor data type for PyTorch tracing. |
| `is_token_input` | `bool` | Optional | `False` | Set `True` if the model takes integer token IDs rather than floating-point features. |
| `vocab_size` | `int` | Optional | `100` | Upper bound range for dummy token indices during model tracing. |

#### Returns
- **`str`**: Path to the generated TorchScript (`.pt`) model.

---

## 3. Models Module (`biogax.models`)

### `TorchModelWrapper`
PyTorch model adapter that encapsulates one-hot encoding, inference probability prediction, and residue-level XAI feature attribution via Captum Integrated Gradients.

Supports both **standard single-input models** (e.g. sequence $	o$ one-hot tensor) and **multi-input / multi-modal models** (e.g. sequence $	o$ one-hot + CGR matrix + codon embeddings).

#### Initialization Parameters (`TorchModelWrapper.__init__`)

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `model` | `torch.nn.Module` | **Required** | N/A | PyTorch model instance or loaded TorchScript model. |
| `config` | `BioGAXConfig` | **Required** | N/A | `BioGAXConfig` instance containing sequence length, target class, and IG steps. |
| `channel_first` | `bool` | Optional | `True` | Dimension order for default single-input one-hot encoding: `True` for `(B, C, L)`, `False` for `(B, L, C)`. |
| `feature_extractors` | `List[Callable]` | Optional | `None` | List of transformation functions for multi-input models. Each function maps a single sequence string to a NumPy array. |
| `input_dtypes` | `List[torch.dtype]` | Optional | `None` | List of PyTorch dtypes corresponding to each `feature_extractor`. Defaults to `torch.float32` for all branches. |

#### Methods

##### `predict(sequences, batch_size=128)`
Computes the predicted target class probability score for a list of sequences.
- **`sequences`** (`List[Union[str, List[str]]]`, **Required**): List of sequence strings or character lists.
- **`batch_size`** (`int`, Optional, default `128`): Inference batch size.
- **Returns**: `np.ndarray` of shape `(N,)` with probability scores in $[0, 1]$.

##### `compute_saliency(sequences, saliency_input_index=0)`
Computes residue-level importance attributions (saliency map) using Integrated Gradients.
- **`sequences`** (`List[Union[str, List[str]]]`, **Required**): Input sequence list.
- **`saliency_input_index`** (`int`, Optional, default `0`): For multi-input models, indicates which input branch to compute feature attributions for.
- **Returns**: `np.ndarray` of shape `(N, max_seq_len)` containing attribution scores per sequence position.

---

### `BaseModelWrapper`
Abstract Base Class defining the interface for custom model wrappers.

```python
from biogax.models import BaseModelWrapper

class CustomModelWrapper(BaseModelWrapper):
    def predict(self, sequences: List[Union[str, List[str]]]) -> np.ndarray:
        ...
    
    def compute_saliency(self, sequences: List[Union[str, List[str]]]) -> np.ndarray:
        ...
```

---

## 4. Operators Module (`biogax.operators`)

The operators module defines crossover, mutation, and biological sequence transformation strategies.

### Crossover Operators

#### `XAIGuidedCrossover`
Default crossover operator for standard DNA, RNA, and Protein sequences.
- Identifies critical motif regions using smoothed Integrated Gradients attribution scores.
- Selects crossover breakpoints in low-attribution (less critical) regions to recombine parental alleles while keeping functional motifs intact.
- **Parameters**: `min_k` (`int`, default `3`), `max_k` (`int`, default `9`), `align_mode` (`str`, default `"left"`).

#### `StandardTwoPointCrossover`
Classical uniform two-point genetic crossover without XAI attribution weighting.
- Selects two random crossover points and swaps the enclosed segment between two parent sequences.
- **Parameters**: `align_mode` (`str`, default `"left"`).

#### `InFrameCrossover`
Specialized crossover operator for RNA sequences containing an open reading frame (CDS).
- **CDS Region (`[cds_start, cds_end)`)**: All crossover cut points and exchanged segment lengths are strictly aligned to codon boundaries (`cds_start + 3*k`, length as a multiple of 3). This guarantees that reading frames are preserved and frameshift mutations are completely avoided.
- **5' and 3' UTR Regions**: Standard arbitrary single-nucleotide cut sites are permitted.
- **Parameters**:
  - `min_k` (`int`, default `3`): Minimum crossover segment length in codons/residues.
  - `max_k` (`int`, default `9`): Maximum crossover segment length in codons/residues.
  - `align_mode` (`str`, default `"left"`): Sequence alignment direction.
  - `cds_start` (`Optional[int]`, default `None`): Start index of CDS.
  - `cds_end` (`Optional[int]`, default `None`): End index of CDS.
  - `has_stop_codon` (`bool`, default `False`): Whether terminal 3 nucleotides represent a stop codon.

#### `BaseCrossover`
Abstract Base Class for custom crossover strategies. Subclasses implement `__call__(ind1, ind2, saliency1=None, saliency2=None)`.

---

### Mutation Operators

#### `XAIGuidedMutator`
Default mutation operator for standard DNA, RNA, and Protein evolution.
- Inverts Integrated Gradients attribution values into position-specific mutation probabilities: residues with lower attribution scores receive higher mutation probabilities, focusing exploration on tolerant positions while preserving critical functional hotspots.
- **Parameters**: `base_prob` (`float`, default `0.05`), `factor` (`float`, default `3.0`).

#### `StandardMutator`
Uniform point mutation operator applying random single-residue substitutions across unmasked positions at a constant mutation probability `indpb`.
- **Parameters**: `indpb` (`float`, default `0.05`).

#### `SynonymousMutator`
Specialized mutation operator tailored for RNA sequences with coding regions (CDS).
- **CDS Region (`[cds_start, cds_end)`)**: Mutates unmasked codons only into synonymous codons that encode the exact same amino acid (via `get_synonymous_codons`). Guarantees 100% preservation of translated protein sequence. When `has_stop_codon=False`, strictly avoids generating premature stop codons (`UAA`, `UAG`, `UGA`).
- **5' and 3' UTR Regions**: Applies standard random nucleotide substitutions at probability `indpb`.
- **Parameters**:
  - `indpb` (`float`, default `0.05`): Per-position / per-codon mutation probability.
  - `cds_start` (`Optional[int]`, default `None`): 0-indexed start of CDS.
  - `cds_end` (`Optional[int]`, default `None`): Exclusive end of CDS.
  - `has_stop_codon` (`bool`, default `False`): Whether sequence terminates with a stop codon.

#### `BackgroundMutations`
Static utility class providing baseline genetic variation operators for population seeding and background exploration.

##### Standard Methods
- `mutate_substitutions_masked(seq, mask, alphabet, min_k=1, max_k=3)`: Random single-nucleotide substitutions at unmasked positions.
- `insertion_masked(seq, mask, alphabet, max_seq_len, min_k=1, max_k=3)`: Inserts nucleotides while respecting `max_seq_len`.
- `deletion_masked(seq, mask, alphabet, min_k=1, max_k=3)`: Deletes unmasked nucleotides.
- `shuffle_segment_masked(seq, mask, min_len=3, max_len=8)`: Shuffles an unmasked segment.
- `reverse_segment_masked(seq, mask, min_len=3, max_len=8)`: Inverts/reverses an unmasked segment.

##### RNA-Specific Methods
- `mutate_synonymous_codons_masked(seq, mask, cds_start, cds_end=None, has_stop_codon=False, min_k=1, max_k=5)`:
  Mutates 1 to $k$ unmasked codons in the CDS to synonymous codons, strictly preserving translated amino acids.
- `mutate_utr_substitutions_masked(seq, mask, cds_start, cds_end=None, has_stop_codon=False, alphabet=None, min_k=1, max_k=5)`:
  Mutates 1 to $k$ unmasked nucleotides in 5' UTR or 3' UTR without touching the CDS.
- `shuffle_utr_segment_masked(seq, mask, cds_start, cds_end=None, has_stop_codon=False, min_len=3, max_len=8)`:
  Shuffles a segment strictly confined within 5' UTR or 3' UTR.
- `reverse_utr_segment_masked(seq, mask, cds_start, cds_end=None, has_stop_codon=False, min_len=3, max_len=8)`:
  Reverses a segment strictly confined within 5' UTR or 3' UTR.
- `mutate_rna_synonymous_population_seed(seq, mask, alphabet, cds_start, cds_end=None, has_stop_codon=False)`:
  Generates a diverse initial individual for population initialization: applies synonymous codon mutations in the CDS and optional substitutions/shuffles/reversals in UTRs while guaranteeing 100% amino acid identity.

#### `BaseMutator`
Abstract Base Class for custom mutation strategies. Subclasses implement `__call__(ind, alphabet, saliency=None)`.

---

### Codon and Translation Utilities

BioGA-X provides codon lookup and translation functions for analyzing coding sequences:

#### `get_synonymous_codons(codon: str) -> List[str]`
Returns all synonymous alternative codons for a given triplet codon (excluding the input codon itself). Automatically handles and preserves RNA (`U`) or DNA (`T`) notation.
```python
from biogax import get_synonymous_codons

print(get_synonymous_codons("GAA"))  # ['GAG'] (Glu)
print(get_synonymous_codons("AUG"))  # [] (Met has no synonyms)
print(get_synonymous_codons("UUU"))  # ['UUC'] (Phe)
```

#### `translate_sequence(seq: str, cds_start: int = 0, cds_end: Optional[int] = None) -> str`
Translates a nucleotide sequence (DNA or RNA) from `cds_start` to `cds_end` into an amino acid sequence using the standard genetic code (`CODON_TO_AA`).
```python
from biogax import translate_sequence

rna = "CUGCACUCUGUUAUGGCAAAAGAUAUGGAGGUUGGUACUUAA"
protein = translate_sequence(rna, cds_start=12, cds_end=42)
print("Protein:", protein)  # 'MAKDMEVGT*'
```

#### `resolve_cds_boundaries(seq_len: int, cds_start: Optional[int], cds_end: Optional[int], has_stop_codon: bool) -> Tuple[int, int]`
Helper function that resolves and validates `(cds_start, cds_end)` indices based on sequence length, user configuration, and stop codon presence.

#### Predefined Codon Constants
- `CODON_TO_AA` (`Dict[str, str]`): Maps 64 triplet codons (standard DNA/RNA) to single-letter amino acid symbols or `'*'` for stop codons.
- `STOP_CODONS` (`Set[str]`): Set of stop codons in DNA and RNA (`{'TAA', 'TAG', 'TGA', 'UAA', 'UAG', 'UGA'}`).
- `STOP_CODONS_DNA` / `STOP_CODONS_RNA` (`Set[str]`): DNA- and RNA-specific stop codon sets.
- `AA_TO_CODONS` (`Dict[str, List[str]]`): Reverse lookup mapping each amino acid to its corresponding codons.

---

## 5. Engine Module (`biogax.engine`)

### `EvolutionEngine`
The central genetic algorithm engine executing population initialization, multi-objective NSGA-II selection, and convergence-based early stopping.

#### Automatic Operator Selection
When `is_rna_syn` is active (`seq_type == SequenceType.RNA`, `cds_start is not None`, and `is_synonymous=True`):
- Default crossover is set to `InFrameCrossover`.
- Default mutation is set to `SynonymousMutator`.
- Population initialization uses `BackgroundMutations.mutate_rna_synonymous_population_seed`.

Otherwise:
- Default crossover is `XAIGuidedCrossover`.
- Default mutation is `XAIGuidedMutator`.
- Population initialization uses standard background mutations.

#### Initialization Parameters (`EvolutionEngine.__init__`)

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `config` | `BioGAXConfig` | **Required** | N/A | Hyperparameter configuration object. |
| `model` | `BaseModelWrapper` | **Required** | N/A | Model wrapper providing `predict()` and `compute_saliency()`. |
| `crossover_strategy` | `BaseCrossover` | Optional | `None` | Custom crossover operator (defaults to `InFrameCrossover` if RNA synonymous mode is active, otherwise `XAIGuidedCrossover`). |
| `mutation_strategy` | `BaseMutator` | Optional | `None` | Custom mutation operator (defaults to `SynonymousMutator` if RNA synonymous mode is active, otherwise `XAIGuidedMutator`). |

#### Properties
- **`is_rna_syn`** (`bool`): Returns `True` if RNA synonymous mutation workflow is active.

#### Method: `evolve`
Runs the multi-objective directed evolution loop.

```python
engine.evolve(
    seed_sequence: str,
    seed_mask: Optional[List[bool]] = None
) -> EvolutionResult
```

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `seed_sequence` | `str` | **Required** | N/A | Starting template biological sequence. |
| `seed_mask` | `List[bool]` | Optional | `None` | Boolean mask of length matching `seed_sequence`. Positions set to `True` are strictly protected from mutation and crossover. |

##### Stop Codon Auto-Protection
If `config.has_stop_codon=True` and `config.cds_start is not None`, the terminal 3 nucleotides of the CDS are automatically set to `True` in `seed_mask`, preventing mutations to the stop codon.

##### Multi-Objective Weighted Evaluation
- **Elite Right-Upper Top-K Tracking**: `_select_right_upper_topk(fits, w=None)` ranks non-dominated candidates by scalarized score:
  $$	ext{Score} = w \cdot S_{	ext{cnn}} + (1.0 - w) \cdot S_{	ext{sim}}$$
  where $w$ defaults to `config.normalized_weights[0]`.
- **Best Candidate Selection**: The best overall individual across generations is selected by maximizing the weighted composite fitness:
  $$	ext{Composite} = w_{	ext{cnn}} \cdot S_{	ext{cnn}} + w_{	ext{sim}} \cdot S_{	ext{sim}}$$
  where $(w_{	ext{cnn}}, w_{	ext{sim}}) = 	ext{config.normalized\_weights}$.

---

### `EvolutionResult`
Container dataclass storing optimization outputs, best sequences, and trajectory statistics.

#### Attributes

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `best_sequence` | `str` | Evolved sequence that achieved the highest weighted composite score ($w_{	ext{cnn}} \cdot 	ext{Score} + w_{	ext{sim}} \cdot 	ext{Sim}$). |
| `best_score` | `float` | Deep learning model prediction score of `best_sequence`. |
| `best_sim_score` | `Optional[float]` | Sequence similarity score (Needleman–Wunsch) of `best_sequence` relative to the starting seed sequence. |
| `history_df` | `pandas.DataFrame` | Generation-by-generation summary containing columns: `gen`, `mean_cnn`, `mean_sim`, `ru_cnn`, `ru_sim`. |
| `pareto_front` | `List[str]` | Non-dominated Pareto-optimal sequences balancing model fitness and sequence similarity. |
| `final_population` | `List[str]` | Complete set of candidate sequences in the final generation population. |
| `final_fitness` | `Optional[np.ndarray]` | Fitness array of shape `(N, 2)` storing `[model_score, seq_similarity]` for each individual in the final population. |
| `final_pop` | `Optional[List]` | Complete list of DEAP individuals from the final generation. |

---

## 6. Visualization Module (`biogax.visualization`)

BioGA-X provides a dedicated visualization module containing publication-ready plotting utilities to evaluate sequence logos, evolutionary convergence trajectories, and multi-objective Pareto trade-offs.

All functions are exposed at the top-level package namespace:
```python
from biogax import (
    plot_sequence_logo,
    plot_evolution_history,
    plot_pareto_scatter
)
```

---

### `plot_sequence_logo`

Generates a publication-quality Sequence Logo visualization with reference axis alignment. Supports DNA, RNA, and Protein sequences with adaptive scaling, customizable gradients (Match vs. Mutant), and region-of-interest (ROI) zooming.

#### Parameters

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `target` | `Union[EvolutionResult, List[str]]` | **Required** | N/A | `EvolutionResult` instance or a list of evolved sequence strings. |
| `ref_seq` | `str` | **Required** | `None` | Reference/seed sequence for alignment and mutation contrast. |
| `config` | `BioGAXConfig` | Optional | `None` | Configuration object to auto-infer alphabet, `align_mode`, `max_seq_len`, and `top_k`. |
| `top_k` | `int` | Optional | `None` | Number of top-performing sequences to visualize. Defaults to `config.top_k` or all sequences. |
| `alphabet` | `List[str]` | Optional | `None` | Custom alphabet list. Auto-inferred if `None`. |
| `align_mode` | `str` | Optional | `None` | Alignment padding direction: `"left"` or `"right"`. Auto-inferred from `config.align_mode` if available. |
| `max_len` | `int` | Optional | `None` | Maximum window length $L$ for alignment padding/truncation. |
| `window` | `Tuple[int, int]` | Optional | `None` | Region of Interest (ROI) slicing `(start_idx, end_idx)` (0-indexed). |
| `match_colors` | `List[str]` | Optional | `["#E0E0E0", "#808080", "#006400"]` | Color gradient for residues matching the reference sequence. |
| `mismatch_colors` | `List[str]` | Optional | `["#E0E0E0", "#FFB6C1", "#B22222"]` | Color gradient for mutated residues. |
| `title` | `str` | Optional | `None` | Custom plot title. |
| `ax` | `matplotlib.axes.Axes` | Optional | `None` | Existing Matplotlib Axes to render on. |
| `figsize` | `Tuple[float, float]` | Optional | `None` | Figure dimensions `(width, height)`. Dynamically scaled if `None`. |
| `dpi` | `int` | Optional | `300` | Resolution of the generated plot. |
| `show_colorbar` | `bool` | Optional | `True` | Whether to display the Match/Mutant frequency colorbar legend. |
| `save_path` | `str` | Optional | `None` | Path to save the plot figure (e.g. `"logo.pdf"`, `"logo.png"`). |
| `show` | `bool` | Optional | `False` | Whether to call `plt.show()` immediately. |

#### Returns
- **`Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]`**: The figure and axes objects.

---

### `plot_evolution_history`

Plots the generation-by-generation evolution convergence trajectory for Top-K individuals across generations. The primary (left) axis displays the Top-K Model Score, and the secondary (right) axis displays the Top-K Sequence Similarity.

#### Parameters

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `history` | `Union[EvolutionResult, pd.DataFrame]` | **Required** | N/A | `EvolutionResult` object or the `history_df` DataFrame. |
| `config` | `BioGAXConfig` | Optional | `None` | Configuration object used to retrieve `top_k`. |
| `top_k` | `int` | Optional | `None` | Top-K threshold to annotate and label (defaults to `config.top_k` or `20`). |
| `title` | `str` | Optional | `None` | Custom plot title. |
| `ax` | `matplotlib.axes.Axes` | Optional | `None` | Matplotlib axes to render on. |
| `figsize` | `Tuple[float, float]` | Optional | `(8.0, 4.5)` | Figure dimension `(width, height)`. |
| `dpi` | `int` | Optional | `300` | Resolution of the plot. |
| `save_path` | `str` | Optional | `None` | Filepath to save the plot figure. |
| `show` | `bool` | Optional | `False` | Whether to call `plt.show()` immediately. |

#### Returns
- **`Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]`**: `(fig, ax1)` where `ax1` is the primary axis.

---

### `plot_pareto_scatter`

Plots the Pareto front distribution for the final population, highlighting the Top-K right-upper non-dominated individuals based on the multi-objective weighted score.

#### Parameters

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `target` | `Union[EvolutionResult, List, np.ndarray]` | **Required** | N/A | `EvolutionResult` instance, list of DEAP individuals (`final_pop`), or an `(N, 2)` fitness array. |
| `config` | `BioGAXConfig` | Optional | `None` | Configuration object used to infer default `top_k` and `w` (`config.normalized_weights[0]`). |
| `top_k` | `int` | Optional | `None` | Number of top right-upper individuals to highlight. |
| `w` | `Optional[float]` | Optional | `None` | Weight for scalarized rank score: `w * Score + (1.0 - w) * Similarity`. Defaults to `None`, which auto-infers `config.normalized_weights[0]` (or `0.5` if `config` is not provided). |
| `title` | `str` | Optional | `None` | Custom plot title. |
| `xlabel` | `str` | Optional | `"Similarity (Needleman–Wunsch)"` | Horizontal axis label. |
| `ylabel` | `str` | Optional | `"Model score (Target probability)"` | Vertical axis label. |
| `pop_color` | `str` | Optional | `"#2b5c8f"` | Scatter color for general population points. |
| `topk_color` | `str` | Optional | `"#e76f51"` | Scatter color for highlighted Top-K points. |
| `ax` | `matplotlib.axes.Axes` | Optional | `None` | Existing Matplotlib axes to render on. |
| `figsize` | `Tuple[float, float]` | Optional | `(7.0, 6.0)` | Figure dimension `(width, height)`. |
| `dpi` | `int` | Optional | `300` | Resolution of the plot. |
| `save_path` | `str` | Optional | `None` | Filepath to save the plot figure. |
| `show` | `bool` | Optional | `False` | Whether to call `plt.show()` immediately. |

#### Returns
- **`Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]`**: The figure and axes objects.

#### Code Example
```python
from biogax import plot_pareto_scatter

# Automatically highlights Top-K individuals according to config.normalized_weights
fig, ax = plot_pareto_scatter(
    target=result,
    config=config,
    top_k=20,
    save_path="pareto_scatter.png",
    show=True
)
```
