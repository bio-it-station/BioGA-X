# Quickstart Guide

This guide will walk you through setting up **BioGA-X** and running your first directed sequence evolution workflow.

---

## Installation

You can install the official BioGA-X package via `pip`:

```bash
pip install biogax
```

Or install the required dependencies directly:

```bash
pip install torch captum deap biopython pandas numpy matplotlib
```

---

## Basic Workflow

A complete directed evolution workflow with BioGA-X involves three straightforward steps:

```
┌────────────────────────┐     ┌────────────────────────┐     ┌────────────────────────┐
│  1. Configure Engine   │ ──> │   2. Wrap Deep Model   │ ──> │   3. Run Evolution     │
│   (BioGAXConfig)       │     │  (TorchModelWrapper)   │     │   (EvolutionEngine)    │
└────────────────────────┘     └────────────────────────┘     └────────────────────────┘
```

---

### Step 1: Configure Evolution Parameters

Set up target sequence specifications, genetic algorithm population parameters, and XAI guidance settings:

```python
from biogax import BioGAXConfig, SequenceType

# Configure for protein or nucleotide sequence optimization
config = BioGAXConfig(
    seq_type=SequenceType.PROTEIN,  # SequenceType.PROTEIN, SequenceType.DNA, or SequenceType.RNA
    max_seq_len=70,                 # Maximum sequence length
    pop_size=100,                   # Population size per generation
    n_gen=50,                       # Number of generations
    target_class=1,                 # Target class index to maximize
    top_k=20,                       # Elite population tracked for convergence
    xai_guided_p=0.5,               # Probability of applying XAI-guided operators
    device="cuda"                   # Hardware device ("cuda" or "cpu")
)
```

---

### Step 2: Wrap Your Deep Learning Model

BioGA-X uses `TorchModelWrapper` to handle sequence encoding, model inference, and Captum Integrated Gradients (XAI) feature attribution automatically.

```python
import torch
from biogax.models import TorchModelWrapper
from model import CNNModel  # Your PyTorch neural network class

# 1. Instantiate model and load checkpoint weights
my_model = CNNModel(num_classes=2, seq_len=70)
ckpt = torch.load("./best_model_weights.pth", map_location="cuda")
my_model.load_state_dict(ckpt)

# 2. Wrap model using TorchModelWrapper with your config
model_wrapper = TorchModelWrapper(
    model=my_model,
    config=config,
    channel_first=True  # Set True for (Batch, Channel, Length) or False for (Batch, Length, Channel)
)
```

> **Tip:** If your model is trained in TensorFlow/Keras or ONNX, you can convert it to TorchScript directly with `convert_to_pt`:
> ```python
> from biogax import convert_to_pt
> pt_path = convert_to_pt("my_tf_model.h5", output_path="converted_model.pt", config=config)
> ```

---

### Step 3: Run Directed Evolution

Initialize `EvolutionEngine` and evolve your starting (seed) sequence. You can also specify a boolean `seed_mask` to protect critical functional motifs from mutation or crossover:

```python
from biogax import EvolutionEngine

# 1. Initialize the evolution engine
engine = EvolutionEngine(config=config, model=model_wrapper)

# 2. Define starting seed sequence
seed_seq = "MAESKVVVPESVLKKIKRQEEWALAKKDEAVAAKKKSVEARKLIFKRAEQYAKEYAEKD"

# Optional: Protect the first 10 amino acids from being mutated (e.g., binding site or signal peptide)
seed_mask = [True] * 10 + [False] * (len(seed_seq) - 10)

# 3. Execute evolution loop
result = engine.evolve(seed_sequence=seed_seq, seed_mask=seed_mask)

# 4. Inspect optimization results
print("================ Optimization Summary ================")
print(f"Original Seed Score : {model_wrapper.predict([seed_seq])[0]:.4f}")
print(f"Best Evolved Score  : {result.best_score:.4f}")
print(f"Best Evolved Sequence: {result.best_sequence}")
```

---

### Step 4: Visualize Evolution Trajectory

The returned `EvolutionResult` contains a Pandas DataFrame tracking fitness and sequence similarity over generations:

```python
import matplotlib.pyplot as plt

# Plot best score (ru_cnn) and population average (mean_cnn) across generations
result.history_df.plot(x="gen", y=["ru_cnn", "mean_cnn"], marker="o")
plt.title("BioGA-X Evolution Trajectory")
plt.xlabel("Generation")
plt.ylabel("Target Class Score")
plt.grid(True)
plt.show()
```
