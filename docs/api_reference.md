# API Reference

Detailed parameter documentation and usage examples for the main classes and methods in the BioGA-X framework.

---

## 1. Config Module (`biogax.config`)

### `BioGAXConfig`
Central configuration class managing all genetic algorithm hyperparameters, sequence settings, and hardware options.

#### Parameters

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `seq_type` | `SequenceType` | Optional | `SequenceType.PROTEIN` | Sequence type (`SequenceType.DNA` or `SequenceType.PROTEIN`). Automatically sets the alphabet. |
| `max_seq_len` | `int` | Optional | `70` | Maximum length for input sequence padding/one-hot encoding. |
| `target_class` | `int` | Optional | `1` | Index of the target class in model output to maximize. |
| `num_classes` | `int` | Optional | `2` | Total number of classes predicted by the model. |
| `pop_size` | `int` | Optional | `100` | Population size per generation. |
| `n_gen` | `int` | Optional | `100` | Maximum number of generations to execute. |
| `base_mut_prob` | `float` | Optional | `0.05` | Base mutation rate per unmasked sequence position. |
| `align_mode` | `str` | Optional | `"left"` | Sequence alignment direction (`"left"` or `"right"`). |
| `top_k` | `int` | Optional | `20` | Number of elite individuals tracked for calculating convergence and early stopping. |
| `growth_threshold` | `float` | Optional | `0.001` | Minimum performance gain required over generations to prevent stagnation count. |
| `no_growth_limit` | `int` | Optional | `3` | Maximum allowed stagnant generations before triggering early stopping. |
| `ig_steps` | `int` | Optional | `30` | Number of integral steps for Captum Integrated Gradients XAI. |
| `xai_guided_p` | `float` | Optional | `0.5` | Probability of applying XAI-guided operators vs. standard operators. |
| `device` | `str` | Optional | `"cuda"` | Hardware device for PyTorch model execution (`"cuda"` or `"cpu"`). |

#### Code Example

```python
from biogax import BioGAXConfig, SequenceType

# Create a configuration for protein sequence evolution
config = BioGAXConfig(
    seq_type=SequenceType.PROTEIN,
    max_seq_len=70,
    pop_size=100,
    n_gen=50,
    target_class=1,
    top_k=20,
    device="cuda"
)
```

---

## 2. Models Module (`biogax.models`)

### `TorchModelWrapper`
PyTorch model adapter that encapsulates input one-hot encoding, model prediction, and Captum Integrated Gradients (XAI) feature attribution.

#### Initialization Parameters (`TorchModelWrapper.__init__`)

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `model` | `torch.nn.Module` | **Required** | N/A | Instantiated PyTorch neural network model loaded with weights. |
| `target_class` | `int` | **Required** | N/A | Target class output index to maximize. |
| `seq_len` | `int` | Optional | `70` | Maximum sequence length expected by the model. |
| `device` | `str` | Optional | `"cuda"` | Hardware compute device (`"cuda"` or `"cpu"`). |
| `batch_size` | `int` | Optional | `128` | Inference batch size for evaluating sequence populations. |
| `ig_steps` | `int` | Optional | `30` | Number of steps for Integrated Gradients attribution computation. |

#### Methods

##### `predict(sequences)`
Predicts target class probability scores for a list of sequences.
- **`sequences`** (`List[Union[str, List[str]]]`, **Required**): List of input sequences.
- **Returns**: `np.ndarray` of shape `(BatchSize,)` containing target class probabilities.

##### `compute_saliency(sequences)`
Computes residue-level XAI feature attributions (saliency maps) via Integrated Gradients.
- **`sequences`** (`List[Union[str, List[str]]]`, **Required**): List of input sequences.
- **Returns**: `np.ndarray` of shape `(BatchSize, SequenceLength)` containing attribution scores per position.

#### Code Example

```python
import torch
from biogax.models import TorchModelWrapper
from model import CNNModel  # User's custom neural network

# 1. Instantiate model and load weights
model = CNNModel(num_classes=2, seq_len=70)
model.load_state_dict(torch.load("best_model_weights.pth"))

# 2. Wrap model with TorchModelWrapper
model_wrapper = TorchModelWrapper(
    model=model,
    target_class=1,
    seq_len=70,
    device="cuda"
)

# 3. Predict target class probability for a sequence
scores = model_wrapper.predict(["MAESKVVVPESVLKKIKRQEEWALAKKDEAVAAKKKSVEARKLIFKRAEQYAKEYAEKD"])
print("Target Class Probability:", scores[0])
```

---

## 3. Engine Module (`biogax.engine`)

### `EvolutionEngine`
Core genetic algorithm engine managing population initialization, multi-objective NSGA-II selection, XAI-guided operators, and early stopping.

#### Initialization Parameters (`EvolutionEngine.__init__`)

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `config` | `BioGAXConfig` | **Required** | N/A | Configuration object containing hyper-parameters. |
| `model` | `BaseModelWrapper` | **Required** | N/A | Model wrapper instance for fitness evaluation and XAI saliency computation. |
| `crossover_strategy` | `BaseCrossover` | Optional | `None` | Custom crossover operator. Defaults to `XAIGuidedCrossover`. |
| `mutation_strategy` | `BaseMutator` | Optional | `None` | Custom mutation operator. Defaults to `XAIGuidedMutator`. |

#### Method: `evolve`
Executes the NSGA-II directed evolution loop.

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `seed_sequence` | `str` | **Required** | N/A | Starting seed sequence to evolve from. |
| `seed_mask` | `List[bool]` | Optional | `None` | Boolean mask array of same length as `seed_sequence`. `True` positions are protected from mutation/crossover. Defaults to all `False`. |

- **Returns**: An `EvolutionResult` object.

#### Code Example

```python
from biogax import BioGAXConfig, EvolutionEngine
from biogax.models import TorchModelWrapper

# Prepare Config and Wrapped Model
config = BioGAXConfig(n_gen=50, pop_size=100)
engine = EvolutionEngine(config=config, model=model_wrapper)

# Define seed sequence and protect the first 10 amino acids
seed_seq = "MAESKVVVPESVLKKIKRQEEWALAKKDEAVAAKKKSVEARKLIFKRAEQYAKEYAEKD"
seed_mask = [True] * 10 + [False] * (len(seed_seq) - 10)

# Run evolution
result = engine.evolve(seed_sequence=seed_seq, seed_mask=seed_mask)
print("Best Evolved Sequence:", result.best_sequence)
print("Best Target Score:    ", result.best_score)
```

---

### `EvolutionResult` (Dataclass)
Data container storing optimization outputs returned by `engine.evolve()`.

#### Properties

| Property | Type | Description |
| :--- | :--- | :--- |
| `best_sequence` | `str` | Single best evolved sequence achieving the highest target class score. |
| `best_score` | `float` | Target class probability score achieved by `best_sequence`. |
| `history_df` | `pandas.DataFrame` | DataFrame containing stats per generation (`mean_cnn`, `mean_sim`, `ru_cnn`, `ru_sim`). |
| `pareto_front` | `List[str]` | List of non-dominated Pareto optimal sequences from the final generation. |
| `final_population` | `List[str]` | Complete list of all sequences in the final generation population. |

#### Code Example

```python
# Access result attributes
print("Best Sequence:", result.best_sequence)
print("Best Score:   ", result.best_score)

# Plot generation history curve directly using Pandas
result.history_df.plot(x="gen", y=["ru_cnn", "mean_cnn"])
```
