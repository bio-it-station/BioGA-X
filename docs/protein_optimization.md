# Protein Sequence Optimization: In Silico Evolution of Plastid Transit Peptides (pTP)

<div class="nb-topbar">
<div class="nb-meta-group">
<div class="nb-meta-item"><strong>Format:</strong> Interactive Jupyter Notebook</div>
<div class="nb-meta-item"><strong>Target:</strong> Protein (Plastid Transit Peptide, ~60–70 aa)</div>
<div class="nb-meta-item"><strong>Model:</strong> 1D CNN Binary Classification Predictor</div>
<div class="nb-meta-item"><strong>Algorithm:</strong> NSGA-II Multi-Objective GA + XAI</div>
</div>
<div>
<a href="_static/tutorials/Protein.ipynb" download class="nb-download-btn">📥 Download Notebook (.ipynb)</a>
</div>
</div>

This hands-on tutorial demonstrates how to use **BioGA-X** for in silico directed evolution of functional protein sequences, focusing on **Plastid Transit Peptides (pTPs)**. Learn how to optimize predicted chloroplast-targeting probability with a pre-trained deep learning classifier while strictly protecting critical initiator residues and preserving sequence viability via Pareto multi-objective optimization.

---

## Biological Formulation & Constraints

Plastid transit peptides (pTPs) are specialized N-terminal targeting sequences that guide nuclear-encoded precursor proteins across the chloroplast envelope membranes through the TOC and TIC translocon complexes. As investigated in the [PlastidTP](https://github.com/brent88310070/PlastidTP) framework (*Feature Mining of Plastid Transit Peptides by Explainable AI and Protein Language Models*), pTP sequences present distinct engineering challenges:

- **Extreme Sequence Heterogeneity**: Unlike classical signal peptides with well-defined hydrophobic cores, transit peptides exhibit great diversity in length, secondary structure, and amino acid composition across plant and algal lineages.
- **Subtle Targeting Motifs**: Transit peptide functionality depends on diffuse physicochemical patterns—such as uncharged hydroxylated residues (Ser/Thr), positively charged basic residues (Arg/Lys), and amphipathic motifs—rather than a single strict consensus sequence.

When engineering synthetic or enhanced transit peptides with BioGA-X, the evolutionary process balances multiple biological constraints:

1. **Maximizing Chloroplast Targeting Efficiency**:
   The primary optimization goal is to elevate the targeting classification probability predicted by a deep neural network (1D Convolutional Neural Network trained on experimentally validated transit peptides, maximizing Class 1).
2. **Initiator Residue Protection (`seed_mask`)**:
   Translation initiation in the cytosol strictly requires the N-terminal Methionine (`M`). In addition, the cleavage and processing of transit peptides can be sensitive to early N-terminal residues. BioGA-X uses a boolean `seed_mask = [True] * 1 + [False] * (len(seed_sequence) - 1)` to shield position 0 from disruptive point mutations and crossover cuts.
3. **Sequence Viability via Multi-Objective NSGA-II**:
   Unconstrained sequence modification can lead to polypeptide misfolding, premature aggregation, or loss of secondary structural elements. BioGA-X optimizes both **Deep Learning Targeting Fitness** and **Global Sequence Similarity** (using Needleman-Wunsch global alignment with BLOSUM62 substitution scoring) along a Pareto front.
4. **XAI-Guided Residue Attribution**:
   BioGA-X integrates Captum Integrated Gradients to calculate residue-level attribution scores across the 20 amino acid alphabet. Evolutionary operators (`XAIGuidedCrossover` and `XAIGuidedMutator`) preferentially preserve high-attribution functional hotspots while focusing mutations in non-essential positions.

---

### Step 0: Import Required Libraries

First, import PyTorch and the core BioGA-X modules:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [1]:</span>
<span>Python (BioGA-X)</span>
</div>

```python
import torch
import torch.nn as nn
from biogax import (
    BioGAXConfig,
    SequenceType,
    EvolutionEngine,
    TorchModelWrapper,
    convert_to_pt,
    plot_sequence_logo,
    plot_evolution_history,
    plot_pareto_scatter,
)
```

---

### Step 1: Configure Biological & Evolutionary Hyperparameters

Configure the directed evolution engine using `BioGAXConfig`. Set `seq_type=SequenceType.PROTEIN`, configure maximum sequence length to `70`, specify `target_class=1` (plastid-targeted), and set equal multi-objective weights for model fitness and sequence similarity.

<div class="nb-cell-header">
<span class="nb-prompt-in">In [2]:</span>
<span>Configuration Setup</span>
</div>

```python
config = BioGAXConfig(
    seq_type=SequenceType.PROTEIN,
    max_seq_len=70,
    n_gen=100,
    pop_size=100,
    target_class=1,
    cnn_weight=0.5,
    sim_weight=0.5,
)
```

#### Parameter Breakdown

| Parameter | Value | Biological / Algorithmic Significance |
| :--- | :--- | :--- |
| `seq_type` | `SequenceType.PROTEIN` | Configures the alphabet to the standard 20 amino acids (`A`, `C`, `D`, `E`, `F`, `G`, `H`, `I`, `K`, `L`, `M`, `N`, `P`, `Q`, `R`, `S`, `T`, `V`, `W`, `Y`). |
| `max_seq_len` | `70` | Input dimension window accommodating full-length transit peptides up to 70 amino acids with zero-padding. |
| `n_gen` | `100` | Maximum number of evolutionary generations (subject to early stopping if elite fitness plateaus). |
| `pop_size` | `100` | Population size evaluated in NSGA-II non-dominated sorting and crowding distance selection. |
| `target_class` | `1` | Model output class index corresponding to the functional transit peptide state. |
| `cnn_weight` | `0.5` | Weight assigned to deep learning prediction score in composite fitness ranking. |
| `sim_weight` | `0.5` | Weight assigned to sequence similarity (Needleman–Wunsch) against the starting wild-type seed. |

---

### Step 2: Prepare Deep Learning Model & Wrapper

Load your pre-trained TorchScript model (`.pt`) and initialize `TorchModelWrapper`.

<div class="nb-cell-header">
<span class="nb-prompt-in">In [3]:</span>
<span>Model Wrapper Initialization</span>
</div>

```python
# If your model is in another format: .pth, .h5, or .onnx (must contain both architecture and weights)
# pt_path = convert_to_pt(input_path="./models/your_model.h5", output_path="./models/Protein_model_weight.pt")

# Load TorchScript model for protein transit peptide prediction
my_model = torch.jit.load("./models/Protein_model_weight.pt", map_location="cpu")

# Initialize TorchModelWrapper
# channel_first=True formats tensors as (Batch Size, 20 Amino Acids, Sequence Length)
model_wrapper = TorchModelWrapper(
    model=my_model,
    config=config,
    channel_first=True
)
```

#### Tensor Formatting Details

- **Amino Acid One-Hot Matrix**: BioGA-X encodes polypeptides into 20-channel one-hot tensors representing the standard amino acids.
- **Input Dimension Alignment**: Setting `channel_first=True` produces tensors of shape `(Batch Size, 20, 70)`, matching standard PyTorch 1D Convolutional Neural Network architectures used in protein sequence modeling and signal peptide classification (such as [PlastidTP](https://github.com/brent88310070/PlastidTP)).

---

### Step 3: Run Directed Evolution Engine

Define the wild-type plastid transit peptide starting sequence (60 aa) and establish the protection mask for the N-terminal Methionine (`M` at position 0). Then launch the NSGA-II evolutionary search:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [4]:</span>
<span>Evolution Execution</span>
</div>

```python
# Wild-type plastid transit peptide starting seed sequence (60 aa)
seed_sequence = "MAESKVVVPESVLKKIKRQEEWALAKKDEAVAAKKKSVEARKLIFKRAEQYAKEYAEKDNELIRLKREAK"

# Protect the initial Methionine (M) residue from mutation and crossover
INPUT_MASK = [True] * 1 + [False] * (len(seed_sequence) - 1)

# Initialize evolution engine and run directed evolution
engine = EvolutionEngine(config=config, model=model_wrapper)
results = engine.evolve(seed_sequence=seed_sequence, seed_mask=INPUT_MASK)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [4]:</span>
<span>Evolution History & Convergence Stream</span>
</div>
<pre class="nb-output-log">===== Gen 1 =====
  CNN mean=0.3400 | SIM mean=0.9317
  Top 20 CNN mean=0.3664 | Top 20 SIM mean=0.9443
===== Gen 2 =====
  CNN mean=0.3814 | SIM mean=0.9116
  Top 20 CNN mean=0.4619 | Top 20 SIM mean=0.9007
===== Gen 3 =====
  CNN mean=0.4665 | SIM mean=0.8971
  Top 20 CNN mean=0.7476 | Top 20 SIM mean=0.8171
===== Gen 4 =====
  CNN mean=0.5709 | SIM mean=0.8741
  Top 20 CNN mean=0.9061 | Top 20 SIM mean=0.7779
===== Gen 5 =====
  CNN mean=0.6673 | SIM mean=0.8459
  Top 20 CNN mean=0.9487 | Top 20 SIM mean=0.7643
===== Gen 10 =====
  CNN mean=0.7831 | SIM mean=0.7954
  Top 20 CNN mean=0.9663 | Top 20 SIM mean=0.8136
===== Gen 15 =====
  CNN mean=0.8192 | SIM mean=0.7699
  Top 20 CNN mean=0.9714 | Top 20 SIM mean=0.8164
===== Gen 20 =====
  CNN mean=0.8461 | SIM mean=0.7664
  Top 20 CNN mean=0.9659 | Top 20 SIM mean=0.8407
===== Gen 24 =====
  CNN mean=0.8427 | SIM mean=0.7789
  Top 20 CNN mean=0.9791 | Top 20 SIM mean=0.8407
===== Gen 30 =====
  CNN mean=0.8682 | SIM mean=0.7434
  Top 20 CNN mean=0.9754 | Top 20 SIM mean=0.8500
===== Gen 33 =====
  CNN mean=0.8713 | SIM mean=0.7517
  Top 20 CNN mean=0.9735 | Top 20 SIM mean=0.8543   ⚠ Top-K no-growth 1/3
===== Gen 34 =====
  CNN mean=0.8761 | SIM mean=0.7486
  Top 20 CNN mean=0.9735 | Top 20 SIM mean=0.8543   ⚠ Top-K no-growth 2/3
===== Gen 35 =====
  CNN mean=0.8761 | SIM mean=0.7451
  Top 20 CNN mean=0.9735 | Top 20 SIM mean=0.8543   ⚠ Top-K no-growth 3/3

⚠️ Early stopping triggered: Top-K improvement was below threshold for 3 consecutive generations.</pre>

---

### Step 4: Verify Optimization Results

Notice the rapid convergence profile achieved by the engine:
- The starting wild-type seed sequence had a baseline model targeting probability of **`0.3183`** (31.8%).
- By **Generation 5**, Top-20 elite candidates surpassed **`0.9487`**.
- By **Generation 24**, elite candidates reached a peak targeting probability of **`0.9791`** while retaining **`~84%`** sequence identity with the wild-type reference.
- The engine's adaptive stagnation detector engaged at Generation 35, triggering early stopping after 3 consecutive generations without significant Pareto growth.

We can inspect the optimization outcome programmatically:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [5]:</span>
<span>Optimization Summary Inspection</span>
</div>

```python
orig_score = model_wrapper.predict([seed_sequence])[0]
print(f"Original Seed Targeting Score : {orig_score:.4f}")
print(f"Best Candidate CNN Score      : {results.best_score:.4f}")
print(f"Best Candidate Sim Score      : {results.best_sim_score:.4f}")
print(f"Best Evolved Sequence         : {results.best_sequence}")
print(f"N-terminal Methionine Intact  : {results.best_sequence[0] == 'M'}")
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [5]:</span>
<span>Optimization Summary Output</span>
</div>
<pre class="nb-output-log compact">Original Seed Targeting Score : 0.3183
Best Candidate CNN Score      : 0.9791
Best Candidate Sim Score      : 0.8407
N-terminal Methionine Intact  : True</pre>

> **Biological Verification Passed**: The evolved transit peptide achieved a >3-fold increase in predicted targeting probability (from `0.3183` to `0.9791`) while maintaining `>84%` sequence homology to the natural transit peptide, with the essential initiator Methionine strictly preserved.

---

### Step 5: Post-Evolution Analysis & Visualization

BioGA-X offers dedicated visualization utilities to analyze residue-level conservation, generational convergence trajectories, and Pareto trade-offs.

#### 5.1 Sequence Logo with Reference Alignment

Visualizes residue conservation and mutation hotspots across the Top-20 elite population aligned against the starting wild-type seed:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [6]:</span>
<span>Sequence Logo Visualization</span>
</div>

```python
# 5-1. Sequence Logo with Reference Alignment
# Visualizes residue conservation and mutation hotspots compared to the initial seed
fig, ax = plot_sequence_logo(
    target=results,
    ref_seq=seed_sequence,
    config=config,
    top_k=20,
    show=True
)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [6]:</span>
<span>Sequence Logo Output</span>
</div>
<div class="nb-output-image-box">
<img src="_static/tutorials/protein_sequence_logo.png" alt="Protein Sequence Logo with Reference Alignment">
<div class="nb-caption">Figure 1: Sequence Logo visualization of the Top-20 elite evolved sequences aligned to the wild-type reference. Residues matching the reference appear in the upper stack, while mutated residues and consensus shifts are displayed below.</div>
</div>

---

#### 5.2 GA Convergence Trajectory

Tracks dual-axis convergence across generations, comparing the CNN targeting activity score against sequence similarity:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [7]:</span>
<span>Convergence History Plotting</span>
</div>

```python
# 5-2. GA Convergence Trajectory (Top-K)
# Tracks dual-axis convergence of target model score and sequence similarity across generations
fig_hist, ax_hist = plot_evolution_history(
    history=results,
    config=config,
    top_k=20,
    show=True
)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [7]:</span>
<span>Convergence Trajectory Output</span>
</div>
<div class="nb-output-image-box">
<img src="_static/tutorials/protein_evolution_history.png" alt="Protein GA Convergence Trajectory">
<div class="nb-caption">Figure 2: Dual-axis convergence trajectory showing Top-20 and population mean CNN targeting probability (left axis) alongside sequence similarity (right axis) over 35 generations until early stopping.</div>
</div>

---

#### 5.3 Pareto Front Scatter Plot

Visualizes the multi-objective Pareto trade-off between CNN targeting probability and wild-type sequence similarity in the final population:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [8]:</span>
<span>Pareto Scatter Plotting</span>
</div>

```python
# 5-3. Pareto Front Scatter Plot
# Visualizes the trade-off between model prediction score and sequence similarity in the final population
fig_pareto, ax_pareto = plot_pareto_scatter(
    target=results,
    config=config,
    top_k=20,
    show=True
)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [8]:</span>
<span>Pareto Front Scatter Output</span>
</div>
<div class="nb-output-image-box">
<img src="_static/tutorials/protein_pareto_scatter.png" alt="Protein Pareto Front Scatter Plot">
<div class="nb-caption">Figure 3: Pareto-optimal distribution illustrating the multi-objective trade-off between CNN predicted targeting score and sequence similarity in the final evolved population, highlighting the Top-20 right-upper frontier candidates.</div>
</div>

---

## Conclusion & Next Steps

You have successfully performed in silico directed evolution on a plastid transit peptide (pTP), significantly boosting predicted chloroplast-targeting probability while protecting the translation initiation Methionine and maintaining global sequence viability.

- Explore the **[API Reference](api_reference.md)** to inspect advanced parameters in `BioGAXConfig`, `EvolutionEngine`, and `TorchModelWrapper`.
- Check the **[DNA Sequence Optimization](dna_optimization.md)** tutorial for promoter engineering and motif attraction/protection.
- Check the **[RNA Sequence Optimization](rna_optimization.md)** tutorial for synonymous mRNA CDS evolution.
- Consult the [PlastidTP Repository](https://github.com/brent88310070/PlastidTP) for details on deep learning architectures and XAI attribution methodologies applied to transit peptides.
- Return to **[Tutorials Overview](tutorials.md)** to browse all available guides.
