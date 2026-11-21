# Quickstart Guide

This guide will walk you through setting up **BioGA-X** and running your first directed sequence evolution workflow.

---

## Installation

You can install the official BioGA-X package via `pip`:

```bash
pip install biogax
```

And install the required dependencies directly:

```bash
pip install torch captum deap biopython pandas numpy matplotlib
```

---

## Basic Workflow

A complete directed evolution workflow with BioGA-X involves three straightforward steps:

<div class="workflow-steps">
  <a href="#step-1-configure-evolution-parameters" class="workflow-card">
    <div class="step-num">Step 1</div>
    <div class="step-title">Configure Engine</div>
    <div class="step-class">BioGAXConfig</div>
  </a>

  <div class="workflow-arrow"><span>→</span></div>

  <a href="#step-2-wrap-your-deep-learning-model" class="workflow-card">
    <div class="step-num">Step 2</div>
    <div class="step-title">Wrap DL Model</div>
    <div class="step-class">TorchModelWrapper</div>
  </a>

  <div class="workflow-arrow"><span>→</span></div>

  <a href="#step-3-run-directed-evolution" class="workflow-card">
    <div class="step-num">Step 3</div>
    <div class="step-title">Run Evolution</div>
    <div class="step-class">EvolutionEngine</div>
  </a>
</div>

---

### Step 1: Configure Evolution Parameters

Set up target sequence specifications, genetic algorithm population parameters, multi-objective trade-off weights, and XAI guidance settings:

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
    cnn_weight=0.6,                 # Weight for model target score (default: 0.5)
    sim_weight=0.4,                 # Weight for sequence similarity (default: 0.5)
    device="cuda"                   # Hardware device ("cuda" or "cpu")
)
```

> **Motif Attraction & Protection (Optional):** You can also configure `target_motif="GAATATTC"` (or degenerate IUPAC nucleotide motifs such as `"CANNTG"` / `"GAATWTTC"` for DNA/RNA), `motif_threshold=0.8`, and `protect_motif=True` to dynamically attract and lock desired functional motifs using biochemical substitution matrix guidance.
>
> **Note on Multi-Objective Weights:** `cnn_weight` and `sim_weight` control the balance between maximizing deep learning model predictions and preserving sequence homology (Needleman–Wunsch similarity). BioGA-X automatically normalizes these weights (`config.normalized_weights`) to guide Top-K elite selection and determine the overall best individual.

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
print(f"Original Seed Score    : {model_wrapper.predict([seed_seq])[0]:.4f}")
print(f"Best Evolved Score     : {result.best_score:.4f}")
print(f"Best Evolved Similarity: {result.best_sim_score:.4f}")
print(f"Best Evolved Sequence  : {result.best_sequence}")
```

---

### Step 4: (Optional) Visualize Evolution Trajectory and Population

BioGA-X provides built-in visualization tools to inspect optimization dynamics, sequence conservation, and multi-objective Pareto trade-offs:

```python
from biogax import plot_sequence_logo, plot_evolution_history, plot_pareto_scatter

# 1. Sequence Logo with Reference Alignment
# Visualizes residue conservation and mutation hotspots compared to the initial seed
fig_logo, ax_logo = plot_sequence_logo(
    target=result,
    ref_seq=seed_seq,
    config=config,
    top_k=20,
    show=True
)

# 2. GA Convergence Trajectory (Top-K)
# Tracks dual-axis convergence of target model score and sequence similarity across generations
fig_hist, ax_hist = plot_evolution_history(
    history=result,
    config=config,
    top_k=20,
    show=True
)

# 3. Pareto Front Scatter Plot
# Visualizes the trade-off between model prediction score and sequence similarity in the final population.
# Automatically applies config.normalized_weights to identify Top-K right-upper individuals.
fig_pareto, ax_pareto = plot_pareto_scatter(
    target=result,
    config=config,
    top_k=20,
    show=True
)
```

---

For more details on customization options (e.g. subplots embedding, ROI window slicing, custom colormaps, and saving figures), see the [API Reference](api_reference.md).
