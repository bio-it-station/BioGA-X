# Protein Sequence Optimization: In Silico Evolution of Plastid Transit Peptides (pTP)

<div class="nb-topbar">
<div class="nb-meta-group">
<div class="nb-meta-item"><strong>Format:</strong> Interactive Jupyter Notebook</div>
<div class="nb-meta-item"><strong>Target:</strong> Protein (Plastid Transit Peptide, 70 aa)</div>
<div class="nb-meta-item"><strong>Model:</strong> PlastidTP (1D CNN Binary Classifier)</div>
<div class="nb-meta-item"><strong>Algorithm:</strong> NSGA-II Multi-Objective GA + XAI</div>
</div>
<div>
<a href="_static/tutorials/Protein.ipynb" download class="nb-download-btn">📥 Download Notebook (.ipynb)</a>
</div>
</div>

This hands-on tutorial shows how to use **BioGA-X** to improve the chloroplast-targeting efficiency of a **Plastid Transit Peptide (pTP)**. Using the pre-trained **PlastidTP** deep learning classifier and Explainable AI (Integrated Gradients), you will boost predicted targeting probability while protecting the essential starting Methionine (`M`) and keeping the peptide close to its natural sequence.

---

## Biological Background & Goal

**What is a Plastid Transit Peptide (pTP)?**  
Most proteins that work inside plant chloroplasts are actually encoded in the cell nucleus and built in the cytosol. To reach their destination, these proteins carry a short "address tag" (~60–70 amino acids) at their N-terminus (start) called a **plastid transit peptide (pTP)**. This tag guides the protein across the chloroplast membranes through the **TOC and TIC** import complexes.

**Why are pTPs challenging to engineer?**  
As studied in [PlastidTP](https://github.com/brent88310070/PlastidTP) (*Feature Mining of Plastid Transit Peptides by Explainable AI and Protein Language Models*), pTPs do not share a single rigid motif:
- **High Sequence Diversity**: Natural transit peptides vary widely in length and amino acid order across plants and algae.
- **Broad Chemical Preferences**: Instead of one fixed pattern, functional pTPs rely on general physicochemical traits—such as being rich in **Serine (`S`)** and **Threonine (`T`)**, containing positively charged residues (**`R`/`K`**), and keeping negatively charged acidic residues (**Aspartate `D`** and **Glutamate `E`**) low.

### Key Design Rules in This Tutorial

1. **Maximize Chloroplast Targeting Probability**: Increase the Class 1 probability predicted by the pre-trained **PlastidTP** 1D CNN.
2. **Protect the Starting Methionine (`seed_mask`)**:  
   Protein translation in the cytosol always starts with an N-terminal Methionine (`M` at position 0). Passing a boolean `seed_mask` locks position 0 so mutations and crossovers can never alter it.
3. **Preserve Sequence Viability (NSGA-II)**:  
   Changing too many amino acids at once can cause misfolding or loss of function. BioGA-X optimizes **Targeting Score** and **Global Sequence Similarity** (Needleman–Wunsch alignment) together along a Pareto front.
4. **Accelerate Search with XAI Guidance**:  
   Using **Integrated Gradients**, BioGA-X scores how important each residue is to the model's prediction. By default (`xai_guided_p=0.5`), mixing XAI-guided and random operators reaches high-confidence scores (≥ `0.95`) **nearly 2× faster** than random search alone—while keeping key beneficial residues intact.

### Workflow Overview

1. **Step 0–1**: Import BioGA-X and configure the protein alphabet, length (`70`), and equal multi-objective weights.
2. **Step 2**: Load the pre-trained **PlastidTP** TorchScript model and wrap it with `TorchModelWrapper`.
3. **Step 3**: Define the starting seed peptide and Methionine protection mask, then run `EvolutionEngine`.
4. **Step 4**: Check the improvement in targeting score, sequence similarity, and N-terminal `M` conservation.
5. **Step 5**: Visualize residue changes (sequence logo), convergence curves, and the Pareto front.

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

Set up `BioGAXConfig` for protein optimization. We specify `seq_type=SequenceType.PROTEIN`, a maximum length of `70` amino acids, `target_class=1` (chloroplast-targeted), and equal weights (`0.5` / `0.5`) for model score and sequence similarity.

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

| Parameter | Value | What It Does |
| :--- | :--- | :--- |
| `seq_type` | `SequenceType.PROTEIN` | Uses the standard 20 amino acid alphabet (`A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y`). |
| `max_seq_len` | `70` | Maximum peptide length expected by the model (shorter peptides are zero-padded). |
| `n_gen` | `100` | Maximum number of generations (stops automatically if Top-20 fitness plateaus). |
| `pop_size` | `100` | Number of candidate peptides evaluated in each NSGA-II generation. |
| `target_class` | `1` | Output class index representing a functional plastid transit peptide. |
| `cnn_weight` | `0.5` | Weight given to the deep learning targeting score when ranking Top-K candidates. |
| `sim_weight` | `0.5` | Weight given to global sequence similarity against the wild-type seed. |

---

### Step 2: Prepare Deep Learning Model & Wrapper

Load the pre-trained **PlastidTP** TorchScript model (`.pt`) and wrap it with `TorchModelWrapper` so BioGA-X can run both batch predictions and Integrated Gradients attribution.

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

#### How Sequences Are Encoded

- **20-Channel One-Hot Matrix**: Each amino acid is encoded as a 20-dimensional one-hot vector.
- **Input Shape**: Setting `channel_first=True` formats each batch as `(Batch Size, 20, 70)`, matching standard PyTorch 1D CNN layers used in [PlastidTP](https://github.com/brent88310070/PlastidTP).

---

### Step 3: Run the Directed Evolution Engine

Define the starting 70 aa wild-type seed sequence and create `INPUT_MASK` to lock the N-terminal Methionine (`M` at index 0). Then launch `engine.evolve()`:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [4]:</span>
<span>Evolution Execution</span>
</div>

```python
# Wild-type plastid transit peptide starting seed sequence (70 aa)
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

Look at how smoothly the engine converges:
- **Start (Wild-Type)**: Baseline chloroplast-targeting probability is **`0.3183`** (31.8%).
- **Generation 5**: Top-20 candidates already jump past **`0.9487`**.
- **Generation 24**: Elite candidates peak at **`0.9791`** while recovering sequence similarity to **`~84%`**.
- **Generation 35**: Early stopping automatically ends the run once Top-20 improvement plateaus for 3 consecutive generations.

Let's print a quick summary of the best evolved peptide:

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

> **Biological Check Passed**: Predicted chloroplast-targeting probability increased more than **3-fold** (from `0.3183` to `0.9791`) while keeping **>84%** sequence similarity to the wild-type peptide and strictly preserving the starting Methionine (`M`).

---

### Step 5: Post-Evolution Analysis & Visualization

Inspect which amino acids changed, how fitness and similarity converged, and how the final Pareto front looks.

#### 5.1 Sequence Logo with Reference Alignment

Compare the Top-20 evolved peptides against the wild-type seed. Residues kept identical to the reference appear in **green**, while engineered substitutions appear in **red**. Notice how BioGA-X reflects genuine transit peptide biology—keeping beneficial **Serine (`S`)** residues while selectively replacing unfavorable negatively charged residues (**`D`/`E`**) at flexible sites:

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
<div class="nb-caption">Figure 1: Sequence logo of the Top-20 evolved transit peptides aligned to the wild-type reference. Conserved reference residues are shown in green, and engineered substitutions are highlighted in red.</div>
</div>

---

#### 5.2 GA Convergence Trajectory

Track how the PlastidTP targeting score (left axis) and sequence similarity (right axis) evolve across generations:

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
<div class="nb-caption">Figure 2: Dual-axis convergence curve showing Top-20 and population mean PlastidTP scores (left axis) alongside sequence similarity (right axis) over 35 generations until early stopping.</div>
</div>

---

#### 5.3 Pareto Front Scatter Plot

View the trade-off between chloroplast-targeting probability and sequence similarity in the final generation. Candidates in the upper-right frontier (orange) offer the strongest balance of both goals:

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
<div class="nb-caption">Figure 3: Pareto front showing the trade-off between predicted targeting probability and wild-type sequence similarity in the final population, highlighting Top-20 upper-right candidates.</div>
</div>

---

## Conclusion & Next Steps

You have successfully optimized a plastid transit peptide (pTP) in silico—more than tripling its predicted chloroplast-targeting probability while protecting the N-terminal Methionine and maintaining >84% sequence similarity.

- Explore the **[API Reference](api_reference.md)** to customize `BioGAXConfig`, `EvolutionEngine`, and `TorchModelWrapper`.
- Try the **[DNA Sequence Optimization](dna_optimization.md)** tutorial for plant promoter engineering and motif protection.
- Try the **[RNA Sequence Optimization](rna_optimization.md)** tutorial for 5' UTR and synonymous mRNA CDS engineering.
- Visit the **[PlastidTP Repository](https://github.com/brent88310070/PlastidTP)** to learn more about the transit peptide classifier and XAI feature mining.
- Return to **[Tutorials Overview](tutorials.md)** to browse all guides.
