# DNA Sequence Optimization: AI-designed synthetic promoter to induce auto-luminescence
<div class="nb-topbar">
<div class="nb-meta-group">
<div class="nb-meta-item"><strong>Format:</strong> Interactive Jupyter Notebook</div>
<div class="nb-meta-item"><strong>Target:</strong> DNA (1500 nt Promoter)</div>
<div class="nb-meta-item"><strong>Model:</strong> 1D CNN binary classification model</div>
</div>
<div>
<a href="_static/tutorials/DNA.ipynb" download class="nb-download-btn">📥 Download Notebook (.ipynb)</a>
</div>
</div>

This hands-on tutorial demonstrates how to use **BioGA-X** for in silico directed evolution of full-length regulatory DNA sequences (such as promoters or enhancers). Learn how to optimize transcriptional activity predicted by a pre-trained deep learning model, forming, and protecting essential transcription factor binding sites (TFBS).

---

## Biological Formulation & Constraints

When engineering non-coding regulatory DNA sequences (e.g., core promoters, distal enhancers, or synthetic expression elements) for therapeutic or metabolic engineering applications, evolutionary design algorithms must solve a delicate multi-objective optimization problem:

1. **Maximizing Transcriptional Activity**:
   The primary objective is to elevate the biological activity score predicted by a pre-trained deep neural network (e.g., a 1D Convolutional Neural Network predicting promoter strength or expression level).
2. **Dynamic Motif Formation & Attraction (`target_motif`, `motif_threshold`)**:
   Functional promoters depend on specific transcription factor binding sites (TFBS) to recruit RNA polymerase complexes and transcription factors. In this tutorial, the target motif is **`"GAATATTC"`**.
   - Standard random mutations are statistically unlikely to assemble an 8-nt motif by chance in realistic evolutionary timeframes.
   - BioGA-X scans candidate sequences for windows exhibiting high sequence identity (>= `motif_threshold`, default `0.8`). When detected, targeted nucleotide substitutions are directed toward completing the motif.
3. **Motif Protection Operator (`protect_motif=True`)**:
   Once a target motif is successfully assembled (or pre-existing in the wild-type), standard evolutionary operators (random mutations or crossover cuts) risk corrupting or fragmenting it. BioGA-X registers the motif coordinates into an active **protection mask**, immunizing these positions from subsequent disruptive mutations and constraining crossover recombination points to prevent motif destruction.
4. **Sequence Conservation via Multi-Objective NSGA-II**:
   To avoid generating biologically implausible sequences with severe nucleotide bias, BioGA-X optimizes both **Deep Learning Fitness** and **Global Sequence Similarity** (via Needleman-Wunsch global alignment against the wild-type reference sequence).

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
    plot_motif_trajectory,
    plot_motif_positions,
)
```

---

### Step 1: Configure Biological & Evolutionary Hyperparameters

Set up the configuration using `BioGAXConfig`. We declare the sequence type as DNA, specify a maximum sequence length of `1500`, set the target motif to `"GAATATTC"` with a similarity threshold of `0.8`, enable motif protection, and define the NSGA-II population parameters.

<div class="nb-cell-header">
<span class="nb-prompt-in">In [2]:</span>
<span>Configuration Setup</span>
</div>

```python
config = BioGAXConfig(
    seq_type=SequenceType.DNA,
    max_seq_len=1500,
    pop_size=100,
    n_gen=30,
    base_mut_prob=0.01,
    target_motif="GAATATTC",  # Target Transcription Factor Binding Motif
    motif_threshold=0.8,      # Similarity threshold (>=0.8 triggers directed formation)
    protect_motif=True        # Immunize established motifs from mutation and crossover disruption
)
```

#### Parameter Breakdown

| Parameter | Value | Biological / Algorithmic Significance |
| :--- | :--- | :--- |
| `seq_type` | `SequenceType.DNA` | Restricts the alphabet to DNA nucleotides (`A`, `C`, `G`, `T`). |
| `max_seq_len` | `1500` | Sequence length of the regulatory promoter / enhancer construct. |
| `pop_size` | `100` | Population size maintained in NSGA-II Pareto selection. |
| `n_gen` | `30` | Maximum number of generations for directed evolution. |
| `base_mut_prob` | `0.01` | Background per-nucleotide mutation probability. |
| `target_motif` | `"GAATATTC"` | Specific transcription factor binding motif to engineer into the regulatory sequence. Supports standard IUPAC nucleotide ambiguity codes (`R, Y, S, W, K, M, B, D, H, V, N`, e.g., `"CANNTG"` or `"GAATWTTC"`). |
| `motif_threshold` | `0.8` | Biochemical similarity threshold; candidate sequence windows with $\ge 80\%$ sequence identity to the target motif are recognized as prospective sites for directed motif formation. |
| `protect_motif` | `True` | Automatically shields established motifs from subsequent point mutations and destructive crossover cut points. |

---

### Step 2: Prepare Deep Learning Model & Wrapper

Load your pre-trained TorchScript model (`.pt`) evaluating promoter regulatory activity. Then wrap it with `TorchModelWrapper`.

<div class="nb-cell-header">
<span class="nb-prompt-in">In [3]:</span>
<span>Model Wrapper Initialization</span>
</div>

```python
# Load TorchScript model for DNA promoter activity prediction
my_model = torch.jit.load("./models/DNA_model_weight.pt", map_location="cpu")

# Initialize TorchModelWrapper
# channel_first=False standardizes input shape to (Batch Size, Sequence Length, 4)
model_wrapper = TorchModelWrapper(
    model=my_model,
    config=config,
    channel_first=False
)
```

#### Tensor Formatting Details

- **One-Hot Encoding**: BioGA-X maps DNA nucleotides to standard 4-channel one-hot vectors (`A` &rarr; `[1,0,0,0]`, `C` &rarr; `[0,1,0,0]`, `G` &rarr; `[0,0,1,0]`, `T` &rarr; `[0,0,0,1]`).
- **Channel Dimension Alignment**: When `channel_first=False`, candidate sequences are formatted as tensors of shape `(Batch Size, Sequence Length, Channels)`, corresponding to `(100, 1500, 4)`. This matches standard 1D CNN architectures commonly used for regulatory genomics and chromatin accessibility modeling.

---

### Step 3: Run Directed Evolution Engine

Initialize `EvolutionEngine` with the configuration and wrapped model, then supply the wild-type 1500 nt seed sequence to `engine.evolve()`.

<div class="nb-cell-header">
<span class="nb-prompt-in">In [4]:</span>
<span>Evolution Execution</span>
</div>

```python
# Starting seed sequence (1500 nt wild-type promoter construct)
seed_sequence = (
    "GAATGATTCTTGTGGGACGGATGGGTTGTTCTCCAACATAATCAAGGTAATACTCACTGCTCCTCCTCTTT"
    "GCTTGTCTTATTCCTCAGATTATGCACTAAAACCTGCGTAGAATAACTTCCTCAGTACCTTTTGCTAATTT"
    "TGTTTCTCTCTTTTATGTAGTCACGGATCAAACTGGAGAAAAATAGACGTGAATTTCTTATCAGTTCACTA"
    "GAATCGCAAAGGATGGACAAGAGTTATGATGCTGTGAACAAAAGGGAATGCTGTGTATGTCTTGGGGATTT"
    "GTATCTTTCCGCGGTTAACTGTTCATGCTCTGCTAATCGTTACTCGTGTCTGAACCACATGAGGAAGCTCT"
    "GTGCATGTCCGTGTGACAGAAAGAGTTTTCTCTATAGGTACACTATGGATGAGTTGAATCTTCTCGTTGAA"
    "GCCCTGGAAGGTAAAAAGCTCAGCTCTATGTTCAGATGGGCAGGCATAGATCAAAAATTCTGTGCTTCTCC"
    "AGCCACCACAAGTTCAAAACCCGAAGAAGACAAAGGCAAGGAAACAGATGAGGTTACACCCTGTAATATCA"
    "CGAGGAAAGATGTCGCAGCTGGAACTAAGGACCAGACAAGAGTGAAGGCGAGATCTTTGGCTGATATACTG"
    "AATGTTAAAGATGGAAACAATGATGCAAAGGAGACTTTAGAATCTTGTTCTAAGAAATCAAACAGGCCATG"
    "CGATAACGATTCCTCTGAGGCCAACGCGCCAAAGAAACAGAAGCAGTGATGAATAATGAAGGAGATTGTAG"
    "TTTAGTCACAAAATGCAAGACGATAAAAACACTTTTGTCTTCTTCTTAAATCGATATATGAAGCAACTTTT"
    "TTTTTTGGTAGGCGATACATGAAGCAACTTGATATGTGTTTTGTTTGTTTTGGCTAATAGACAAAAACATT"
    "TTTTTGGTTTCACTAATATTTATTTACGTTGACTCTAACTAAAGTAGAAGGAAAATATTTGACGAAAATAC"
    "AGAGCCNNNGGATTTGATGACTTTATGAGATTGAGATTAGTTTTGACTTTCTTTTTTTGAGAGCTGCGGTT"
    "TTGTAAAAATGGCCCACAATTTCTCTGAAAATTCAAAATTCAGTGCCGGAGATTACTCGTCGTAGTCGTCT"
    "GTGTCAGATTTAGTTCTATTTGCGATAGTGCGAATGGCGGAGACGGACGTCGGAAGTGTGAAGGGGAAGGA"
    "GAAAGGATCGGGAAAGCGCTGGATTTTGCTGATCGGAGCTATAGCTGCCGTTCTGTTAGCCGTCGTGGTCG"
    "CTGTGTTTTTGAATACTCAGAATTCGTCGATTTCTGAATTTACCGGAAAAATATGCAATTGCCGTCAGGTT"
    "AGGTATTTCTAAAAGCTCTTTGTAAGTTTCTGAATTGGATACTTGAGCTCGTGATTAGCTTTGAATCTCAG"
    "CGATTACTTTGATTTTGATTTGTATACTAGACTTCTCAATCGTTTTGATTTTGTTGTTAGGCTGAGCAGCA"
    "GAAGTACAT"
)

engine = EvolutionEngine(config=config, model=model_wrapper)

# The engine executes NSGA-II multi-objective evolution:
# - Objective 1: Maximize 1D CNN predicted regulatory activity score
# - Objective 2: Maximize global sequence similarity (Needleman-Wunsch) against wild-type
# - Operators: Motif attraction towards 'GAATATTC' + motif protection masking
results = engine.evolve(seed_sequence=seed_sequence)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [4]:</span>
<span>Evolution History & Motif Convergence Stream</span>
</div>
<pre class="nb-output-log">===== Gen 0 (Init Pop) =====
  CNN mean=0.0003±0.0001 | SIM mean=0.9979±0.0012
  Top 20 CNN mean=0.0003±0.0001 | Top 20 SIM mean=0.9990±0.0004
  Motif 'GAATATTC' rate: 0/100 (0.0%) | Avg count: 0.00±0.00

===== Gen 1 =====
  CNN mean=0.0010±0.0010 | SIM mean=0.9901±0.0074
  Top 20 CNN mean=0.0003±0.0001 | Top 20 SIM mean=0.9990±0.0004
  Motif 'GAATATTC' rate: 62/100 (62.0%) | Avg count: 0.64±0.52

===== Gen 2 =====
  CNN mean=0.0038±0.0085 | SIM mean=0.9848±0.0119
  Top 20 CNN mean=0.0054±0.0166 | Top 20 SIM mean=0.9957±0.0093
  Motif 'GAATATTC' rate: 73/100 (73.0%) | Avg count: 1.02±0.76

===== Gen 5 =====
  CNN mean=0.1797±0.3176 | SIM mean=0.9718±0.0239
  Top 20 CNN mean=0.7890±0.1575 | Top 20 SIM mean=0.9336±0.0129
  Motif 'GAATATTC' rate: 82/100 (82.0%) | Avg count: 1.95±1.53

===== Gen 10 =====
  CNN mean=0.5496±0.4612 | SIM mean=0.9395±0.0468
  Top 20 CNN mean=0.9921±0.0083 | Top 20 SIM mean=0.9235±0.0127
  Motif 'GAATATTC' rate: 89/100 (89.0%) | Avg count: 4.21±3.02

===== Gen 15 =====
  CNN mean=0.6353±0.4578 | SIM mean=0.9289±0.0561
  Top 20 CNN mean=0.9903±0.0100 | Top 20 SIM mean=0.9350±0.0108
  Motif 'GAATATTC' rate: 89/100 (89.0%) | Avg count: 5.25±4.05

===== Gen 20 =====
  CNN mean=0.6949±0.4386 | SIM mean=0.9266±0.0543
  Top 20 CNN mean=0.9914±0.0101 | Top 20 SIM mean=0.9373±0.0101
  Motif 'GAATATTC' rate: 90/100 (90.0%) | Avg count: 5.35±3.92

===== Gen 25 =====
  CNN mean=0.7240±0.4237 | SIM mean=0.9213±0.0572
  Top 20 CNN mean=0.9932±0.0089 | Top 20 SIM mean=0.9360±0.0113
  Motif 'GAATATTC' rate: 90/100 (90.0%) | Avg count: 5.95±4.18

===== Gen 30 =====
  CNN mean=0.7170±0.4245 | SIM mean=0.9247±0.0558
  Top 20 CNN mean=0.9932±0.0085 | Top 20 SIM mean=0.9391±0.0100
  Motif 'GAATATTC' rate: 90/100 (90.0%) | Avg count: 5.87±4.15</pre>

---

### Step 4: Verify Motif Formation & Population Saturation

Notice how rapidly the directed evolution engine incorporates and protects the motif:
- In **Generation 0**, the wild-type sequence contained **0 occurrences** (0.0% population presence rate) and a baseline CNN score of only `0.0003`.
- By **Generation 1**, motif attraction immediately seeded `"GAATATTC"` into **62%** of the population.
- By **Generation 10**, **89%** of the population carried the motif, with an average of **4.21** copies per promoter, and the Top-20 CNN score reached `0.9921`.
- By **Generation 30**, **90%** of candidates harbored the motif with an average copy number of **5.87**, while retaining **~94% global sequence similarity** (`0.9391`) to the original promoter.

We can inspect the exact number of occurrences in the starting seed sequence versus the best evolved candidate:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [5]:</span>
<span>Motif Verification</span>
</div>

```python
orig_count = seed_sequence.count(config.target_motif)
best_count = results.best_sequence.count(config.target_motif)

print(f"Target Motif: '{config.target_motif}'")
print(f"Occurrences in Wild-Type seed: {orig_count}")
print(f"Occurrences in Best Candidate: {best_count}")
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [5]:</span>
<span>Motif Verification Result</span>
</div>
<pre class="nb-output-log compact">Target Motif: 'GAATATTC'
Occurrences in Wild-Type seed: 0
Occurrences in Best Candidate: 6</pre>

> **Biological Verification Passed**: BioGA-X successfully incorporated **6 functional copies** of the target binding motif `"GAATATTC"` into the 1500 nt promoter without disrupting global promoter architecture, while simultaneously elevating the deep learning transcriptional score from near zero to `0.9932`.

---

### Step 5: Post-Evolution Analysis & Visualization

BioGA-X provides dedicated plotting functions to inspect convergence trajectories, multi-objective trade-offs, and motif dynamics.

#### 5.1 GA Convergence Trajectory

Tracks dual-axis convergence across generations, comparing the CNN activity score against sequence similarity:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [6]:</span>
<span>Convergence History Plotting</span>
</div>

```python
# 5-1. GA Convergence Trajectory (Top-K)
fig_hist, ax_hist = plot_evolution_history(
    history=results,
    config=config,
    top_k=20,
    show=True
)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [6]:</span>
<span>Convergence Trajectory Output</span>
</div>
<div class="nb-output-image-box">
<img src="_static/tutorials/dna_evolution_history.png" alt="DNA Evolution History Trajectory">
<div class="nb-caption">Figure 1: Dual-axis convergence curve tracking mean and Top-20 CNN prediction scores alongside sequence similarity across 30 generations.</div>
</div>

---

#### 5.2 Pareto Front Scatter Plot

Visualizes the multi-objective Pareto trade-off between CNN activity score and wild-type sequence similarity in the final population:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [7]:</span>
<span>Pareto Scatter Plotting</span>
</div>

```python
# 5-2. Pareto Front Scatter Plot
fig_pareto, ax_pareto = plot_pareto_scatter(
    target=results,
    config=config,
    top_k=20,
    show=True
)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [7]:</span>
<span>Pareto Front Scatter Output</span>
</div>
<div class="nb-output-image-box">
<img src="_static/tutorials/dna_pareto_scatter.png" alt="DNA Pareto Front Scatter Plot">
<div class="nb-caption">Figure 2: Pareto-optimal distribution illustrating the multi-objective trade-off between CNN predicted activity and sequence similarity.</div>
</div>

---

#### 5.3 Motif Accumulation & Protection Trajectory

BioGA-X includes `plot_motif_trajectory` specifically for DNA motif engineering. Setting `metric="both"` generates a dual-axis curve visualizing both the **population presence rate (%)** and the **average motif copy count**:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [8]:</span>
<span>Motif Trajectory Plotting</span>
</div>

```python
from biogax import plot_motif_trajectory

# 5-3. Motif Dynamics Across Generations
fig, (ax_rate, ax_count) = plot_motif_trajectory(
    history=results,
    config=config,
    metric="both",
    show=True
)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [8]:</span>
<span>Motif Trajectory Output</span>
</div>
<div class="nb-output-image-box">
<img src="_static/tutorials/dna_motif_trajectory.png" alt="DNA Motif Accumulation and Protection Trajectory">
<div class="nb-caption">Figure 3: Dual-axis motif dynamics tracking population presence rate (%) on the left axis and average motif copy number with standard deviation shading on the right axis.</div>
</div>

---

#### 5.4 Motif Spatial Distribution & Regional ROI Analysis

To resolve exactly where target motifs have assembled along the 1500 nt promoter sequences across the evolved population, BioGA-X provides `plot_motif_positions` (alias for `plot_motif_distribution`).

This visualization provides a coordinated dual-panel view:
- **Global Track (Upper Panel)**: Full sequence coordinate space (0–1500 nt) displaying occurrence frequencies across the final population, with callout badges automatically highlighting major hotspot peaks.
- **Zoomed ROI Track (Lower Panel)**: High-resolution zoom into a specified coordinate window (e.g., `window=(1200, 1400)`), illustrating localized motif presence rates (%) and exact spatial spans.

<div class="nb-cell-header">
<span class="nb-prompt-in">In [9]:</span>
<span>Motif Spatial Distribution Plotting</span>
</div>

```python
from biogax import plot_motif_positions

# 5-4. Focus explicitly on window coordinates [1200, 1400]
fig, (ax_main, ax_zoom) = plot_motif_positions(
    target=results.final_population,
    motif="GAATATTC",
    window=(1200, 1400), # Set your range
    show=True
)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [9]:</span>
<span>Motif Spatial Distribution Output</span>
</div>
<div class="nb-output-image-box">
<img src="_static/tutorials/dna_motif_positions.png" alt="DNA Motif Spatial Distribution and Regional ROI">
<div class="nb-caption">Figure 4: Spatial distribution of target motif positions across the evolved population. The upper panel maps global occurrence frequencies across the full 1500 nt promoter construct with hotspot callouts, while the lower panel zooms in on the designated region of interest (nt 1200–1400).</div>
</div>

---

## Conclusion & Next Steps

You have successfully performed in silico directed evolution on a 1500 nt DNA regulatory promoter construct, achieving high predicted transcriptional activity while actively seeding and protecting the target transcription factor binding motif `"GAATATTC"`.

- Read the **[API Reference](api_reference.md)** to explore operators like `BiochemicalMutator`, `plot_motif_trajectory`, `plot_motif_positions`, and `XAIGuidedCrossover`.
- Check the **[Protein Sequence Optimization](protein_optimization.md)** tutorial for plastid transit peptide (pTP) engineering.
- Check the **[RNA Sequence Optimization](rna_optimization.md)** tutorial for mRNA CDS synonymous engineering.
- Return to **[Tutorials Overview](tutorials.md)** to browse all available guides.
