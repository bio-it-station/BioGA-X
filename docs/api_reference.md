# API Reference

Detailed parameter documentation for all classes, methods, and functions in the BioGA-X framework.

---

## 1. Config Module (`biogax.config`)

### `SequenceType` (Enum)
Defines the biological sequence type for the optimization task.
- `DNA`: DNA sequence alphabet (`A`, `C`, `G`, `T`).
- `PROTEIN`: Amino acid protein sequence alphabet (`A`, `C`, `D`, `E`, `F`, `G`, `H`, `I`, `K`, `L`, `M`, `N`, `P`, `Q`, `R`, `S`, `T`, `V`, `W`, `Y`).

### `BioGAXConfig`
Data configuration class managing all genetic algorithm hyperparameters and system execution settings.

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `seq_type` | `SequenceType` | Optional | `SequenceType.PROTEIN` | Type of sequence to evolve (`DNA` or `PROTEIN`). Determines sequence alphabet. |
| `max_seq_len` | `int` | Optional | `70` | Maximum sequence length for padding/one-hot encoding. |
| `target_class` | `int` | Optional | `1` | Target class index in the deep learning model output to maximize. |
| `num_classes` | `int` | Optional | `2` | Total number of classes predicted by the model. |
| `pop_size` | `int` | Optional | `100` | Population size for each generation in the genetic algorithm. |
| `n_gen` | `int` | Optional | `100` | Maximum number of generations to run. |
| `base_mut_prob` | `float` | Optional | `0.05` | Base mutation probability per residue position. |
| `align_mode` | `str` | Optional | `"left"` | Alignment direction (`"left"` or `"right"`) when comparing sequences of unequal length. |
| `top_k` | `int` | Optional | `20` | Number of top elite individuals used to monitor convergence for early stopping. |
| `growth_threshold` | `float` | Optional | `0.001` | Minimum performance improvement threshold required over consecutive generations. |
| `no_growth_limit` | `int` | Optional | `3` | Number of consecutive stagnant generations allowed before triggering early stopping. |
| `ig_steps` | `int` | Optional | `30` | Number of integration steps for Captum Integrated Gradients (XAI). |
| `xai_guided_p` | `float` | Optional | `0.5` | Probability of choosing XAI-guided operators over standard operators in each crossover/mutation event. |
| `device` | `str` | Optional | `"cuda"` | Hardware compute device for PyTorch model inference (`"cuda"` or `"cpu"`). |

---

## 2. Models Module (`biogax.models`)

### `BaseModelWrapper`
Abstract base class establishing the model adapter interface. All custom model wrappers must implement `predict` and `compute_saliency`.

---

### `TorchModelWrapper`
PyTorch model adapter implementing sequence batching, one-hot transformation, classification score inference, and Captum Integrated Gradients saliency computation.

#### `TorchModelWrapper.__init__`

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `model` | `torch.nn.Module` | **Required** | N/A | The PyTorch neural network model instance (must be instantiated and loaded with weights). |
| `target_class` | `int` | **Required** | N/A | Target classification output index to maximize. |
| `seq_len` | `int` | Optional | `70` | Maximum sequence length expected by the model. |
| `device` | `str` | Optional | `"cuda"` | Hardware compute device for PyTorch tensor computations (`"cuda"` or `"cpu"`). |
| `batch_size` | `int` | Optional | `128` | Inference batch size for processing sequence populations. |
| `ig_steps` | `int` | Optional | `30` | Number of integral approximation steps used by Captum's Integrated Gradients. |

#### `TorchModelWrapper.predict`
Predicts target class probability scores for a batch of input sequences.

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `sequences` | `List[Union[str, List[str]]]` | **Required** | N/A | List of sequences (either as strings or lists of characters/individual tokens) to evaluate. |

* **Returns**: `np.ndarray` of shape `(BatchSize,)` containing target class probabilities.

#### `TorchModelWrapper.compute_saliency`
Computes residue-level feature attributions (saliency maps) via Integrated Gradients.

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `sequences` | `List[Union[str, List[str]]]` | **Required** | N/A | List of input sequences to analyze. |

* **Returns**: `np.ndarray` of shape `(BatchSize, SequenceLength)` representing attribution values per position.

---

## 3. Operators Module (`biogax.operators`)

### Crossover Operators

#### `StandardTwoPointCrossover`
Standard two-point crossover operator that respects protected position masks.

##### `StandardTwoPointCrossover.__init__`

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `min_k` | `int` | Optional | `3` | Minimum segment length to swap during crossover. |
| `max_k` | `int` | Optional | `8` | Maximum segment length to swap during crossover. |
| `align_mode` | `str` | Optional | `"left"` | Alignment direction (`"left"` or `"right"`) for sequence comparison. |

##### `StandardTwoPointCrossover.__call__`

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `ind1` | `DEAP Individual` | **Required** | N/A | First parent individual. |
| `ind2` | `DEAP Individual` | **Required** | N/A | Second parent individual. |
| `saliency1` | `np.ndarray` | Optional | `None` | Saliency map for parent 1 (unused in standard crossover). |
| `saliency2` | `np.ndarray` | Optional | `None` | Saliency map for parent 2 (unused in standard crossover). |

---

#### `XAIGuidedCrossover`
XAI-guided crossover operator that uses saliency map differentials to swap segments where the donor parent exhibits higher feature importance.

##### `XAIGuidedCrossover.__init__`

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `min_k` | `int` | Optional | `3` | Minimum length of the crossover window. |
| `max_k` | `int` | Optional | `8` | Maximum length of the crossover window. |
| `align_mode` | `str` | Optional | `"left"` | Alignment strategy (`"left"` or `"right"`). |

##### `XAIGuidedCrossover.__call__`

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `ind1` | `DEAP Individual` | **Required** | N/A | First parent individual. |
| `ind2` | `DEAP Individual` | **Required** | N/A | Second parent individual. |
| `saliency1` | `np.ndarray` | **Required** | N/A | Feature attribution array for parent 1. |
| `saliency2` | `np.ndarray` | **Required** | N/A | Feature attribution array for parent 2. |

---

### Mutation Operators

#### `StandardMutator`
Standard random substitution mutator.

##### `StandardMutator.__init__`

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `indpb` | `float` | Optional | `0.05` | Independent mutation probability for each unmasked position. |

##### `StandardMutator.__call__`

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `individual` | `DEAP Individual` | **Required** | N/A | Target sequence individual to mutate. |
| `alphabet` | `List[str]` | **Required** | N/A | Available characters (DNA or amino acids) for substitution. |
| `saliency` | `np.ndarray` | Optional | `None` | Attribution map (unused in standard mutation). |

---

#### `XAIGuidedMutator`
XAI-guided mutation operator that scales mutation probabilities inversely with saliency values (unimportant positions mutate more frequently).

##### `XAIGuidedMutator.__init__`

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `base_prob` | `float` | Optional | `0.05` | Base mutation probability. |
| `factor` | `float` | Optional | `3.0` | Scaling multiplier applied to inverse normalized saliency values. |

##### `XAIGuidedMutator.__call__`

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `individual` | `DEAP Individual` | **Required** | N/A | Sequence individual to mutate. |
| `alphabet` | `List[str]` | **Required** | N/A | Allowed characters for substitution. |
| `saliency` | `np.ndarray` | **Required** | N/A | Feature attribution values for each position in the individual. |

---

## 4. Engine Module (`biogax.engine`)

### `EvolutionEngine`
Core genetic algorithm engine managing population initialization, NSGA-II selection, XAI operator execution, and early stopping.

#### `EvolutionEngine.__init__`

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `config` | `BioGAXConfig` | **Required** | N/A | Central configuration object containing hyper-parameters. |
| `model` | `BaseModelWrapper` | **Required** | N/A | Model adapter instance used for fitness evaluation and XAI saliency computation. |
| `crossover_strategy` | `BaseCrossover` | Optional | `None` | Custom crossover operator instance. Defaults to `XAIGuidedCrossover` if `None`. |
| `mutation_strategy` | `BaseMutator` | Optional | `None` | Custom mutation operator instance. Defaults to `XAIGuidedMutator` if `None`. |

#### `EvolutionEngine.evolve`
Runs the complete multi-objective NSGA-II optimization loop.

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `seed_sequence` | `str` | **Required** | N/A | Starting seed sequence to evolve from. |
| `seed_mask` | `List[bool]` | Optional | `None` | Boolean mask array of same length as `seed_sequence`. `True` indicates protected positions that must NOT be modified. Defaults to all `False`. |

* **Returns**: `EvolutionResult` object containing optimization outputs.

---

### `EvolutionResult` (Dataclass)
Data container returning results from `engine.evolve()`.

| Property | Type | Description |
| :--- | :--- | :--- |
| `best_sequence` | `str` | Single best evolved sequence achieving the highest target class score. |
| `best_score` | `float` | Highest target class probability score achieved by `best_sequence`. |
| `history_df` | `pandas.DataFrame` | DataFrame containing generation-by-generation tracking metrics (`mean_cnn`, `mean_sim`, `ru_cnn`, `ru_sim`). |
| `pareto_front` | `List[str]` | List of non-dominated Pareto optimal sequences from the final generation. |
| `final_population` | `List[str]` | Complete list of all sequences in the final generation population. |
