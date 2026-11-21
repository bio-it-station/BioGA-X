# DNA Sequence Optimization: Designing Synthetic Plant Promoters for Auto-Luminescence

<div class="nb-topbar">
<div class="nb-meta-group">
<div class="nb-meta-item"><strong>Format:</strong> Interactive Jupyter Notebook</div>
<div class="nb-meta-item"><strong>Target:</strong> DNA (1500 bp Plant Promoter)</div>
<div class="nb-meta-item"><strong>Model:</strong> PlantCRE-CNN (1D Residual CNN)</div>
<div class="nb-meta-item"><strong>Algorithm:</strong> NSGA-II + XAI + Motif Protection</div>
</div>
<div>
<a href="_static/tutorials/DNA.ipynb" download class="nb-download-btn">📥 Download Notebook (.ipynb)</a>
</div>
</div>

This hands-on tutorial shows how to use **BioGA-X** to optimize a 1500 bp regulatory DNA promoter sequence. Using a pre-trained deep learning model (**PlantCRE-CNN**), you will turn a low-activity wild-type promoter into a strong phosphate-starvation responsive promoter by forming and protecting key transcription factor binding sites—while keeping the rest of the promoter close to its natural sequence.

---

## Biological Background & Goal

**What are promoters and cis-regulatory elements (CREs)?**  
A promoter is a stretch of DNA located upstream of a gene that acts like a control switch. Inside each promoter are short DNA patterns called **cis-regulatory elements (CREs)**—binding sites where transcription factors attach to control *when* and *how strongly* a gene turns on, without changing the protein itself.

**Why optimize plant promoters?**  
One exciting application is building **auto-glowing plant biosensors** that emit visible light as an early warning signal when plants lack essential nutrients such as **phosphate (Pi)**. However, testing different CRE combinations and positions in the lab using CRISPR knock-in screening is slow and expensive.

**How does PlantCRE-CNN help?**  
In the BioGA-X study, we trained **PlantCRE-CNN** (a 1D Residual CNN, 5-fold CV AUROC = `0.930`) on 12 *Arabidopsis thaliana* RNA-seq datasets under normal vs. phosphate-starved conditions. Given a **1500 bp DNA window** around the Transcription Start Site (1000 bp upstream to 500 bp downstream, `-1000` to `+500`), it predicts whether the promoter drives a strong or weak gene response to Pi starvation. Model interpretation confirmed that the network relies heavily on the known core Pi-starvation motif **`GAATATTC`** (the P1BS binding site recognized by PHR1/PHL2 transcription factors).

### Key Design Rules in This Tutorial

1. **Maximize Promoter Activity**: Increase the Pi-starvation response score predicted by PlantCRE-CNN (from near `0.0` toward `1.0`).
2. **Attract & Form Target Motifs (`target_motif`, `motif_threshold`)**:  
   Randomly assembling an exact 8 bp motif (`"GAATATTC"`) by chance is very unlikely in just 30 generations. BioGA-X scans each sequence for near-match windows (similarity ≥ `0.8`) and guides substitutions to complete the motif.
3. **Protect Finished Motifs (`protect_motif=True`)**:  
   Once a `"GAATATTC"` motif is formed (or already present), BioGA-X automatically locks those positions into a **protection mask** so later mutations or crossovers cannot break it.
4. **Preserve Natural Sequence Structure (NSGA-II)**:  
   To prevent unrealistic, heavily scrambled DNA, BioGA-X optimizes **Model Activity** and **Global Sequence Similarity** (Needleman–Wunsch alignment against the wild-type seed) at the same time.

### Workflow Overview

1. **Step 0–1**: Import BioGA-X and configure the DNA length, target motif (`GAATATTC`), and NSGA-II settings.
2. **Step 2**: Load the pre-trained `PlantCRE-CNN` TorchScript model and wrap it with `TorchModelWrapper`.
3. **Step 3**: Run `EvolutionEngine` for 30 generations starting from a low-activity wild-type promoter.
4. **Step 4**: Verify that the motif was successfully created and preserved in the best candidate.
5. **Step 5**: Plot convergence curves, Pareto trade-offs, motif growth, and where motifs appear along the 1500 bp sequence.

---

### Step 0: Import Required Libraries

First, import PyTorch and the BioGA-X modules we need for configuration, model wrapping, evolution, and plotting:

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

Next, create a `BioGAXConfig` object. Here we set the sequence type to DNA, define the 1500 bp promoter length, specify the target motif `"GAATATTC"` with a `0.8` similarity threshold, and turn on motif protection.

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

| Parameter | Value | What It Does |
| :--- | :--- | :--- |
| `seq_type` | `SequenceType.DNA` | Uses the DNA alphabet (`A`, `C`, `G`, `T`). |
| `max_seq_len` | `1500` | Length of the promoter sequence (`-1000` to `+500` around the TSS). |
| `pop_size` | `100` | Number of candidate sequences kept in each NSGA-II generation. |
| `n_gen` | `30` | Maximum number of generations to evolve. |
| `base_mut_prob` | `0.01` | Background per-base mutation rate (1%). |
| `target_motif` | `"GAATATTC"` | The Pi-starvation binding motif to form and protect. Also supports standard IUPAC ambiguity codes (`R, Y, S, W, K, M, B, D, H, V, N`, e.g., `"CANNTG"`). |
| `motif_threshold` | `0.8` | Any 8 bp window with ≥ 80% similarity to the target motif becomes a candidate site for directed motif completion. |
| `protect_motif` | `True` | Locks completed motifs so future mutations and crossover cuts will not damage them. |

---

### Step 2: Prepare Deep Learning Model & Wrapper

Load the pre-trained **PlantCRE-CNN** TorchScript model (`.pt`) and wrap it with `TorchModelWrapper`. The wrapper automatically converts DNA strings into tensors for prediction and computes Integrated Gradients for XAI-guided evolution.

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

#### How Sequences Are Encoded

- **One-Hot Encoding**: Each DNA base is converted into a 4-channel vector (`A` → `[1,0,0,0]`, `C` → `[0,1,0,0]`, `G` → `[0,0,1,0]`, `T` → `[0,0,0,1]`).
- **Input Shape**: Setting `channel_first=False` formats the batch as `(Batch Size, Sequence Length, Channels)` = `(100, 1500, 4)`, matching the expected input shape of `PlantCRE-CNN`.

---

### Step 3: Run the Directed Evolution Engine

Initialize `EvolutionEngine` with your configuration and wrapped model, then pass a 1500 bp wild-type promoter with low baseline activity to `engine.evolve()`.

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

### Step 4: Verify Motif Formation & Population Enrichment

Look at how quickly the engine builds and protects the target motif:
- **Generation 0**: The wild-type promoter has **0 copies** of `"GAATATTC"` and a predicted activity score of only `0.0003`.
- **Generation 1**: Motif attraction immediately forms `"GAATATTC"` in **62%** of the population.
- **Generation 10**: **89%** of candidates contain the motif (average **4.21** copies per sequence), and the Top-20 CNN score jumps to **`0.9921`**.
- **Generation 30**: **90%** of the population carries the motif (average **5.87** copies), while NSGA-II recovers and holds sequence similarity near **94%** (`0.9391`).

Let's compare the motif count in the starting wild-type seed vs. the best evolved promoter:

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

> **Biological Check Passed**: BioGA-X added **6 intact copies** of the Pi-starvation binding motif `"GAATATTC"` into the 1500 bp promoter, raising the predicted activity score from `0.0003` to `0.9932` while preserving ~94% of the original sequence.

---

### Step 5: Post-Evolution Analysis & Visualization

BioGA-X includes built-in plotting tools so you can inspect how fitness improved, how the two objectives traded off, and where motifs were placed along the promoter.

#### 5.1 GA Convergence Trajectory

Track how the predicted promoter activity (CNN score) and sequence similarity change across all 30 generations:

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
<div class="nb-caption">Figure 1: Dual-axis convergence curve showing mean and Top-20 CNN activity scores (blue) alongside sequence similarity (green) over 30 generations. Note how similarity dips briefly during early motif formation and then recovers above 0.94.</div>
</div>

---

#### 5.2 Pareto Front Scatter Plot

View the trade-off between promoter activity and sequence similarity in the final generation. Candidates in the upper-right region give the best balance of both objectives:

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
<div class="nb-caption">Figure 2: Pareto trade-off between PlantCRE-CNN predicted activity and Needleman–Wunsch sequence similarity in the final population, with Top-20 balanced candidates highlighted.</div>
</div>

---

#### 5.3 Motif Accumulation Trajectory

Use `plot_motif_trajectory` with `metric="both"` to see both the **percentage of sequences containing the motif** (left axis) and the **average number of motif copies per sequence** (right axis) over time:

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
<div class="nb-caption">Figure 3: Motif enrichment over 30 generations, tracking population presence rate (%) on the left axis and average copy number per sequence (with ±1 std shading) on the right axis.</div>
</div>

---

#### 5.4 Motif Spatial Distribution & Hotspot Zoom

Where did BioGA-X place the `"GAATATTC"` motifs? Rather than scattering them randomly, BioGA-X concentrates motifs at specific genomic hotspots where near-match sites and high model importance align.

`plot_motif_positions` (alias for `plot_motif_distribution`) shows two coordinated panels:
- **Top Panel (Full 1500 bp Overview)**: Shows where motifs appear across the entire promoter and labels major hotspot peaks.
- **Bottom Panel (Zoomed Window)**: Zooms into a chosen region of interest (here `window=(1200, 1400)`) so you can inspect exact positions and local frequencies.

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
<div class="nb-caption">Figure 4: Spatial map of 'GAATATTC' across the final population. The upper panel shows the full 1500 bp promoter with hotspot peaks, while the lower panel zooms into positions 1200–1400.</div>
</div>

---

## Conclusion & Next Steps

You have successfully optimized a 1500 bp plant promoter in silico—boosting predicted phosphate-starvation activity from `0.0003` to `0.9932`, forming and protecting 6 copies of the `"GAATATTC"` motif at key hotspots, and keeping ~94% of the natural sequence intact.

- Read the **[API Reference](api_reference.md)** to explore `BiochemicalMotifAttractor`, `plot_motif_trajectory`, `plot_motif_positions`, and `XAIGuidedCrossover`.
- Try the **[Protein Sequence Optimization](protein_optimization.md)** tutorial for plastid transit peptide (pTP) engineering.
- Try the **[RNA Sequence Optimization](rna_optimization.md)** tutorial for 5' UTR and synonymous mRNA CDS engineering.
- Return to **[Tutorials Overview](tutorials.md)** to browse all guides.
