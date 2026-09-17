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

```
┌────────────────────────┐     ┌────────────────────────┐     ┌────────────────────────┐
│  1. Configure Engine   │ ──> │   2. Wrap DL Model     │ ──> │   3. Run Evolution     │
│   (BioGAXConfig)       │     │  (TorchModelWrapper)   │     │   (EvolutionEngine)    │
└────────────────────────┘     └────────────────────────┘     └────────────────────────┘
```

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

### Step 4: Visualize Evolution Trajectory and Population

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

## Advanced Feature: RNA Optimization with CDS & Synonymous Mutations

When engineering mRNA constructs (e.g., mRNA vaccines or therapeutic mRNAs), you often want to optimize sequence properties (such as secondary structure stability, translation efficiency, or functional scores predicted by a deep learning model) while **strictly preserving the exact amino acid sequence** encoded by the open reading frame (CDS), avoiding frameshifts, and preserving untranslated regions (UTRs).

BioGA-X provides native, end-to-end support for RNA sequences with coding regions:

```python
from biogax import (
    BioGAXConfig,
    SequenceType,
    EvolutionEngine,
    translate_sequence
)

# Example mRNA sequence: 5' UTR (12 nt) + CDS (30 nt, starts with AUG, ends with UAA) = 42 nt
# Coding region translated: Met Ala Lys Asp Met Glu Val Gly Thr Stop -> MAKDMEVGT*
mrna_seq = "CUGCACUCUGUUAUGGCAAAAGAUAUGGAGGUUGGUACUUAA"
cds_start = 12
cds_end = 42

# 1. Configure RNA synonymous evolution and multi-objective weights
config = BioGAXConfig(
    seq_type=SequenceType.RNA,
    max_seq_len=len(mrna_seq),
    cds_start=cds_start,
    cds_end=cds_end,
    has_stop_codon=True,       # Automatically locks the stop codon (UAA) from mutation
    is_synonymous=True,        # Enforces synonymous mutations in CDS
    cnn_weight=0.7,            # Prioritize target model prediction score
    sim_weight=0.3,            # Balance sequence conservation
    pop_size=50,
    n_gen=30,
    device="cuda"
)

# 2. Run directed evolution
engine = EvolutionEngine(config=config, model=model_wrapper)
result = engine.evolve(seed_sequence=mrna_seq)

# 3. Verify 100% protein sequence preservation
orig_protein = translate_sequence(mrna_seq, cds_start=cds_start, cds_end=cds_end)
evolved_protein = translate_sequence(result.best_sequence, cds_start=cds_start, cds_end=cds_end)

print("Original Protein :", orig_protein)
print("Evolved Protein  :", evolved_protein)
assert orig_protein == evolved_protein, "Protein translation must be 100% preserved!"

print(f"Best Evolved Score     : {result.best_score:.4f}")
print(f"Best Evolved Similarity: {result.best_sim_score:.4f}")
```

### How RNA Synonymous Evolution Works
- **Frame-Preserving Crossover (`InFrameCrossover`)**: Within the CDS region, crossover cut sites and exchange lengths are strictly snapped to codon boundaries (`cds_start + 3*k`, length as a multiple of 3), preventing frameshift mutations. Normal cut sites are permitted within 5' and 3' UTRs.
- **Synonymous Codon Mutation (`SynonymousMutator`)**: In the CDS, unmasked codons mutate only to synonymous codons that produce the identical amino acid, while avoiding premature stop codons when `has_stop_codon=False`. 5' and 3' UTRs undergo nucleotide substitutions.
- **Stop Codon Protection**: When `has_stop_codon=True`, the terminating 3 nucleotides (e.g., `UAA`, `UAG`, `UGA`) are automatically masked and protected from modification.
- **Synonymous Population Seeding**: Population initialization (`BackgroundMutations.mutate_rna_synonymous_population_seed`) introduces diverse synonymous codons into the CDS and random substitutions/shuffles into UTRs while strictly guaranteeing 100% amino acid identity across the starting population.

---

For more details on customization options (e.g. subplots embedding, ROI window slicing, custom colormaps, and saving figures), see the [API Reference](api_reference.md).
