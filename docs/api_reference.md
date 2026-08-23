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
5. [Engine Module (`biogax.engine`)](#5-engine-module-biogaxengine)
   - [`EvolutionEngine`](#evolutionengine)
   - [`EvolutionResult` (Dataclass)](#evolutionresult)

---

## 1. Config Module (`biogax.config`)

### `BioGAXConfig`
Central configuration dataclass managing all genetic algorithm hyperparameters, sequence specifications, XAI settings, and hardware options.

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
| `top_k` | `int` | Optional | `20` | Number of elite individuals tracked for calculating population convergence and early stopping. |
| `growth_threshold` | `float` | Optional | `0.001` | Minimum fitness improvement required across generations to reset stagnation counter. |
| `no_growth_limit` | `int` | Optional | `3` | Maximum consecutive stagnant generations allowed before early stopping triggers. |
| `ig_steps` | `int` | Optional | `30` | Number of Riemann integral approximation steps for Captum Integrated Gradients (IG). |
| `xai_guided_p` | `float` | Optional | `0.5` | Probability of applying XAI-guided operators vs. standard genetic operators. |
| `device` | `str` | Optional | `"cuda"` | Hardware compute device (`"cuda"` or `"cpu"`). |

#### Properties
- **`alphabet`** (`List[str]`): Returns the token vocabulary list according to `seq_type` (e.g., 4 bases for DNA/RNA or 20 standard amino acids for PROTEIN).

#### Code Example

```python
from biogax import BioGAXConfig, SequenceType

config = BioGAXConfig(
    seq_type=SequenceType.DNA,
    max_seq_len=150,
    pop_size=200,
    n_gen=80,
    target_class=0,
    top_k=30,
    xai_guided_p=0.6,
    device="cuda"
)
print("Alphabet size:", len(config.alphabet))  # Output: 4
```

---

### `SequenceType`
Enum defining supported biological sequence categories:
- `SequenceType.DNA` (`"DNA"`): Uses alphabet `['A', 'C', 'G', 'T']`
- `SequenceType.RNA` (`"RNA"`): Uses alphabet `['A', 'C', 'G', 'T']`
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

#### Code Examples

##### Example 1: Convert a Keras/TensorFlow Model (`.h5`)
```python
from biogax import convert_to_pt, BioGAXConfig

config = BioGAXConfig(max_seq_len=100)
# Automatically extracts input shape from H5 graph and converts to TorchScript .pt
pt_model_path = convert_to_pt("my_tf_model.h5", output_path="model.pt", config=config)
```

##### Example 2: Convert PyTorch State Dict / Model (`.pth`)
```python
pt_model_path = convert_to_pt(
    input_path="best_weights.pth",
    output_path="model.pt",
    input_shape=(1, 4, 100)  # (Batch, Channels, SeqLen)
)
```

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
- **Returns**: `np.ndarray` of shape `(N,)` with probability scores in 1$.

##### `compute_saliency(sequences, saliency_input_index=0)`
Computes residue-level importance attributions (saliency map) using Integrated Gradients.
- **`sequences`** (`List[Union[str, List[str]]]`, **Required**): Input sequence list.
- **`saliency_input_index`** (`int`, Optional, default `0`): For multi-input models, indicates which input branch to compute feature attributions for (other branches serve as fixed forward context).
- **Returns**: `np.ndarray` of shape `(N, max_seq_len)` containing attribution scores per sequence position.

#### Code Examples

##### Single-Input Model Example (Default One-Hot)
```python
import torch
from biogax import BioGAXConfig, SequenceType
from biogax.models import TorchModelWrapper
from my_network import SingleInputCNN

# 1. Initialize configuration
config = BioGAXConfig(seq_type=SequenceType.PROTEIN, max_seq_len=70, target_class=1)

# 2. Load model
model = SingleInputCNN(seq_len=70, num_classes=2)
model.load_state_dict(torch.load("model_weights.pth"))

# 3. Create wrapper
wrapper = TorchModelWrapper(model=model, config=config, channel_first=True)

# 4. Predict and compute saliency
seqs = ["MAESKVVVPESVLKKIKRQEEWALAKKDEAVAAKKKSVEARKLIFKRAEQYAKEYAEKD"]
scores = wrapper.predict(seqs)
saliency = wrapper.compute_saliency(seqs)

print("Score:", scores[0])
print("Saliency map shape:", saliency.shape)  # (1, 70)
```

##### Multi-Input Model Example (Multi-Branch / Multi-Modal)
```python
from biogax.models import TorchModelWrapper

# Define custom feature extractors for multi-branch network
feature_extractors = [
    lambda seq: onehot_encoder(seq, max_len=100),       # Branch 0: One-hot (float32)
    lambda seq: cgr_matrix_encoder(seq, grid_size=12),   # Branch 1: CGR matrix (float32)
    lambda seq: codon_index_encoder(seq, max_len=100)    # Branch 2: Codon tokens (int64)
]

input_dtypes = [torch.float32, torch.float32, torch.int64]

wrapper = TorchModelWrapper(
    model=multi_input_model,
    config=config,
    feature_extractors=feature_extractors,
    input_dtypes=input_dtypes
)
```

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

### Crossover Operators
Genetic operators responsible for recombining parental sequences:
- **`XAIGuidedCrossover`** (Default): Selects crossover breakpoints guided by Integrated Gradients attribution peaks to preserve key functional motifs.
- **`StandardTwoPointCrossover`**: Classical uniform two-point genetic crossover.
- **`BaseCrossover`**: Abstract base class for implementing custom crossover strategies.

### Mutation Operators
Genetic operators responsible for generating residue substitutions:
- **`XAIGuidedMutator`** (Default): Biases mutation candidates toward low-attribution (less critical) regions, leaving high-confidence functional residues intact.
- **`StandardMutator`**: Uniform random point mutation operator.
- **`BackgroundMutations`**: Applies background baseline mutation noise across generations.
- **`BaseMutator`**: Abstract base class for custom mutation strategies.

---

## 5. Engine Module (`biogax.engine`)

### `EvolutionEngine`
The central genetic algorithm engine executing population initialization, multi-objective NSGA-II selection, and convergence-based early stopping.

#### Initialization Parameters (`EvolutionEngine.__init__`)

| Parameter | Type | Required / Optional | Default Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| `config` | `BioGAXConfig` | **Required** | N/A | Hyperparameter configuration object. |
| `model` | `BaseModelWrapper` | **Required** | N/A | Model wrapper providing `predict()` and `compute_saliency()`. |
| `crossover_strategy` | `BaseCrossover` | Optional | `None` | Custom crossover operator (defaults to `XAIGuidedCrossover`). |
| `mutation_strategy` | `BaseMutator` | Optional | `None` | Custom mutation operator (defaults to `XAIGuidedMutator`). |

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
| `seed_mask` | `List[bool]` | Optional | `None` | Boolean mask of length matching `seed_sequence`. `True` positions are protected from mutation/crossover. |

- **Returns**: An `EvolutionResult` object containing optimization outputs and history.

---

### `EvolutionResult`
Container dataclass storing optimization outputs and trajectory statistics.

#### Attributes

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `best_sequence` | `str` | Evolved sequence that achieved the highest target class score. |
| `best_score` | `float` | Model prediction score of `best_sequence`. |
| `history_df` | `pandas.DataFrame` | Generation-by-generation summary containing columns: `gen`, `mean_cnn`, `mean_sim`, `ru_cnn`, `ru_sim`. |
| `pareto_front` | `List[str]` | Non-dominated Pareto-optimal sequences balancing model fitness and sequence similarity. |
| `final_population` | `List[str]` | Complete set of candidate sequences in the final generation population. |
