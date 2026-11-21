# RNA Sequence Optimization: Fine-Tuning mRNA Translation Initiation (5' UTR & CDS)

<div class="nb-topbar">
<div class="nb-meta-group">
<div class="nb-meta-item"><strong>Format:</strong> Interactive Jupyter Notebook</div>
<div class="nb-meta-item"><strong>Target:</strong> mRNA (100 nt 5' UTR + 21 nt CDS)</div>
<div class="nb-meta-item"><strong>Model:</strong> TISE-Net (Multi-Input CNN)</div>
<div class="nb-meta-item"><strong>Algorithm:</strong> NSGA-II + Synonymous CDS Rules</div>
</div>
<div>
<a href="_static/tutorials/RNA.ipynb" download class="nb-download-btn">📥 Download Notebook (.ipynb)</a>
</div>
</div>

This hands-on tutorial shows how to use **BioGA-X** to boost **mRNA translation initiation efficiency** across a 121 nt region spanning both the regulatory **5' UTR** and the beginning of the **Coding Sequence (CDS)**—while guaranteeing that the encoded protein stays **100% identical**.

---

## Biological Background & Goal

**Why does the region around the start codon matter?**  
When a cell reads an mRNA molecule to make a protein, the ribosome must recognize the **start codon (`AUG`)**. The nucleotides immediately surrounding `AUG`—especially the **Kozak sequence context** in the 5' untranslated region (5' UTR)—strongly control how efficiently translation starts and how much protein is produced. By tuning these flanking bases, we can increase protein output **without changing the protein sequence itself**.

**How does TISE-Net evaluate mRNA sequences?**  
In the BioGA-X study, we built **TISE-Net**, a three-branch convolutional neural network (5-fold CV AUROC = `0.885`) trained on a tomato translation efficiency dataset (`TIS_TE_b`). Each input is a **121 nt mRNA window** covering **100 nt upstream** (5' UTR, indices `0–99`) and **21 nt downstream** (the first 7 codons of the CDS, indices `100–120`). TISE-Net combines three complementary views of the sequence:
1. **5' UTR One-Hot Matrix (`100 × 4`)**: Captures position-specific signals like the Kozak context and competing upstream `AUG` codons.
2. **Full-Sequence Chaos Game Representation (`12 × 12 × 1`)**: Captures overall nucleotide composition patterns across all 121 nt.
3. **Downstream Codon Indices (`7` codons)**: Captures codon-level context right after the start codon.

### Region-Specific Rules in This Tutorial

Because the 5' UTR and the CDS play different biological roles, BioGA-X applies different evolutionary rules to each region:

1. **Free Regulatory Tuning in the 5' UTR (positions `0–99`)**:  
   Bases in the 5' UTR are not translated into protein, so BioGA-X can freely mutate them (`A`, `C`, `G`, `U`) to strengthen the Kozak context or remove competing upstream `AUG` codons.
2. **Strict Protein Preservation in the CDS (positions `100–120`)**:  
   Any frameshift or missense mutation here would alter the protein. Setting `is_synonymous=True` automatically activates:
   - **`SynonymousMutator`**: Only swaps codons for synonymous ones that encode the exact same amino acid (for example, changing the third "wobble" base such as `AAG` → `AAA`, both encoding Lysine).
   - **`InFrameCrossover`**: Places crossover cuts strictly on codon boundaries (`100 + 3k`) so the reading frame is never shifted.

### Workflow Overview

1. **Step 0–1**: Import BioGA-X and configure the RNA alphabet, CDS boundary (`cds_start=100`), and synonymous rules.
2. **Step 2**: Convert (if needed) and wrap the multi-input **TISE-Net** model with three custom feature extractors.
3. **Step 3**: Run `EvolutionEngine` to jointly optimize predicted translation efficiency and sequence similarity.
4. **Step 4**: Translate both the original and evolved CDS regions to prove the protein sequence is 100% unchanged.
5. **Step 5**: Inspect the results with a sequence logo, convergence curve, and Pareto scatter plot.

---

### Step 0: Import Required Libraries

First, import NumPy, PyTorch, and the core BioGA-X modules:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [1]:</span>
<span>Python (BioGA-X)</span>
</div>

```python
import numpy as np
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
    translate_sequence,
)
```

---

### Step 1: Configure Biological & Evolutionary Hyperparameters

Create a `BioGAXConfig` object tailored for our 121 nt mRNA construct. Setting `cds_start=100` and `is_synonymous=True` tells BioGA-X exactly where the coding region begins and ensures all CDS edits preserve the encoded protein.

<div class="nb-cell-header">
<span class="nb-prompt-in">In [2]:</span>
<span>Configuration Setup</span>
</div>

```python
config = BioGAXConfig(
    seq_type=SequenceType.RNA,
    max_seq_len=121,
    cds_start=100,             # Specify ATG start codon index position (0-indexed)
    has_stop_codon=False,      # Truncated sequence without stop codon; set to False to prevent premature stop codons
    is_synonymous=True,        # Enforce synonymous mutations and open reading frame (ORF) preservation
    align_mode="right",
    no_growth_limit=5,          # Early stopping patience if Top-K individuals stagnate
    n_gen=100,
    pop_size=100,
    target_class=1             # Class index to optimize for classification / activity models
)
```

#### Parameter Breakdown

| Parameter | Value | What It Does |
| :--- | :--- | :--- |
| `seq_type` | `SequenceType.RNA` | Uses the RNA alphabet (`A`, `C`, `G`, `U`) and standard genetic codon table. |
| `cds_start` | `100` | Marks the boundary between the 5' UTR (`0–99`) and the CDS (`100–120`). |
| `is_synonymous` | `True` | Automatically enables `SynonymousMutator` and `InFrameCrossover` in the CDS. |
| `has_stop_codon` | `False` | Tells BioGA-X this 21 nt CDS is a truncated prefix (no terminal stop codon), preventing accidental stop codons. |
| `align_mode` | `"right"` | Anchors alignment from the 3' end when computing sequence similarity. |
| `no_growth_limit` | `5` | Stops evolution early if Top-20 fitness does not improve for 5 straight generations. |
| `n_gen` | `100` | Maximum number of generations. |
| `pop_size` | `100` | Number of candidate mRNAs in each NSGA-II generation. |
| `target_class` | `1` | High translation-initiation efficiency class to maximize. |

---

### Step 2: Prepare the Multi-Input Deep Learning Model

Many real-world genomics models take more than one input tensor. Below we show how to convert a Keras model to TorchScript (optional) and pass custom feature extractors into `TorchModelWrapper`.

#### 2.1 Model Format Conversion (Optional)

If your model was trained in TensorFlow/Keras (`.h5`), ONNX (`.onnx`), or PyTorch (`.pth`), you can convert it into a standalone TorchScript (`.pt`) file with `convert_to_pt`:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [3]:</span>
<span>Model Conversion</span>
</div>

```python
import os
import warnings

# Path for the converted TorchScript weights
model_path = "./models/RNA_model_weight.pt"

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    pt_path = convert_to_pt(
        input_path="/path/to/your/keras_model.h5",
        output_path=model_path,
        config=config
    )
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [3]:</span>
<span>Conversion Log</span>
</div>
<pre class="nb-output-log compact">[Biogax] Loading TensorFlow/Keras model from 'best2_model.h5'...
[Biogax] Detected 3 input(s): [input_seq: (None, 100, 4), input_cgr: (None, 12, 12, 1), input_codon: (None, 7)]
[Biogax] Converting Keras model to ONNX...
[Biogax] Converting ONNX model to PyTorch & tracing TorchScript (.pt)...
[Biogax] SUCCESS: Converted model to TorchScript at './models/RNA_model_weight.pt'.</pre>

#### 2.2 Custom Multi-Feature Extractors

Define the three encoding functions expected by **TISE-Net**:
- **`onehot_pre`**: Converts the 100 nt 5' UTR into a `(100, 4)` one-hot matrix.
- **`cgr_matrix`**: Maps the full 121 nt sequence into a `(12, 12, 1)` Chaos Game Representation (CGR) image capturing global nucleotide patterns.
- **`encode_post_codons`**: Converts the 21 nt CDS into 7 codon indices (`0–63`).

<div class="nb-cell-header">
<span class="nb-prompt-in">In [4]:</span>
<span>Feature Extraction Pipeline</span>
</div>

```python
# Nucleotide mapping for index, one-hot, and base-4 codon conversion
NUC_MAP = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}
CORNERS = {"A": (0, 0), "T": (1, 0), "U": (1, 0), "C": (0, 1), "G": (1, 1)}


def normalize_sequence(seq: str, seq_type: str = "RNA") -> str:
    """Uppercase and validate sequence against allowed nucleotides."""
    seq = str(seq).strip().upper()
    if bad := set(seq) - set(NUC_MAP):
        raise ValueError(f"Invalid characters found for {seq_type}: {sorted(bad)}")
    return seq


def onehot_pre(seq: str, pre: int = 100, seq_type: str = "RNA") -> np.ndarray:
    """Encode the first `pre` nucleotides as a (pre, 4) one-hot array."""
    seq = normalize_sequence(seq, seq_type)[:pre]
    out = np.zeros((pre, 4), dtype=np.float32)
    for i, ch in enumerate(seq):
        out[i, NUC_MAP[ch]] = 1.0
    return out


def encode_post_codons(
    seq: str, pre: int = 100, post: int = 21, seq_type: str = "RNA"
) -> np.ndarray:
    """Encode `post` nucleotides after `pre` into 3-mer codon indices (0..63)."""
    tail = normalize_sequence(seq, seq_type)[pre : pre + post]
    out = []
    for i in range(0, post // 3 * 3, 3):
        codon = tail[i : i + 3]
        if len(codon) == 3:
            # Convert 3-mer to index using base-4: A=0, C=1, G=2, T/U=3
            idx = (
                NUC_MAP[codon[0]] * 16 + NUC_MAP[codon[1]] * 4 + NUC_MAP[codon[2]]
            )
            out.append(idx)
        else:
            out.append(0)
    return np.array(out, dtype=np.int32)


def cgr_matrix(
    seq: str, grid_size: int = 12, log: bool = False, seq_type: str = "RNA"
) -> np.ndarray:
    """Compute Chaos Game Representation (CGR) as a (grid_size, grid_size, 1) matrix."""
    seq = normalize_sequence(seq, seq_type)
    mat = np.zeros((grid_size, grid_size), dtype=np.float32)
    x, y = 0.5, 0.5

    for ch in seq:
        cx, cy = CORNERS[ch]
        x, y = (x + cx) / 2.0, (y + cy) / 2.0
        ix = min(grid_size - 1, int(x * grid_size))
        iy = min(grid_size - 1, int(y * grid_size))
        mat[iy, ix] += 1.0

    if log:
        mat = np.log1p(mat)
    return mat[..., None]
```

#### 2.3 Wrap the Model with `TorchModelWrapper`

Pass the loaded TorchScript model and the list of three feature extractors to `TorchModelWrapper`. During evolution, BioGA-X will automatically batch every candidate population and feed all three tensors into the model.

<div class="nb-cell-header">
<span class="nb-prompt-in">In [5]:</span>
<span>Model Wrapper Initialization</span>
</div>

```python
feature_extractors = [
    lambda seq: onehot_pre(seq, pre=100, seq_type="RNA"),
    lambda seq: cgr_matrix(seq, grid_size=12, seq_type="RNA"),
    lambda seq: encode_post_codons(seq, pre=100, post=21, seq_type="RNA"),
]

# Load TorchScript model
my_model = torch.jit.load("./models/RNA_model_weight.pt", map_location="cpu")

# Create wrapper
model_wrapper = TorchModelWrapper(
    model=my_model,
    config=config,
    feature_extractors=feature_extractors
)
```

---

### Step 3: Run the Directed Evolution Engine

Initialize `EvolutionEngine` and pass the wild-type mRNA seed sequence (100 nt 5' UTR + 21 nt CDS) to `engine.evolve()`.

<div class="nb-cell-header">
<span class="nb-prompt-in">In [6]:</span>
<span>Evolution Execution</span>
</div>

```python
# Starting seed candidate (100 nt 5' UTR + 21 nt truncated CDS)
seed_sequence = (
    "CTGCACTCTGTTTTTCTCAAATCACAAAATTAACCTATTCTTTATCTTTCTTTTTGGTGTACAATACAA"
    "ATGGCAAAAGATATGGAGGTTGGTACTGAATATGCACCAAAAGATTTACCAA"
)

engine = EvolutionEngine(config=config, model=model_wrapper)

# The engine automatically attaches InFrameCrossover and SynonymousMutator:
# - 5' UTR (0~99): Standard nucleotide mutations
# - CDS (100~120): 100% synonymous codon substitutions
# - Crossover: Constrained to codon boundaries (100 + 3*k)
results = engine.evolve(seed_sequence=seed_sequence)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [6]:</span>
<span>Evolution History & Convergence Stream</span>
</div>
<pre class="nb-output-log">===== Gen 1 =====
  CNN mean=0.8356 | SIM mean=0.9495
  Top 20 CNN mean=0.8858 | Top 20 SIM mean=0.9471

===== Gen 5 =====
  CNN mean=0.9124 | SIM mean=0.9412
  Top 20 CNN mean=0.9381 | Top 20 SIM mean=0.9395

===== Gen 10 =====
  CNN mean=0.9348 | SIM mean=0.9380
  Top 20 CNN mean=0.9492 | Top 20 SIM mean=0.9354

===== Gen 15 =====
  CNN mean=0.9421 | SIM mean=0.9351
  Top 20 CNN mean=0.9549 | Top 20 SIM mean=0.9318
  ⚠ Top-K no-growth 5/5

⚠️ Early stopping triggered: Top-K improvement was below threshold for 5 consecutive generations.</pre>

---

### Step 4: Verify Protein Sequence Conservation

Let's translate both the starting mRNA seed and the best evolved mRNA into amino acids to confirm that no frameshift or missense mutations occurred in the CDS:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [7]:</span>
<span>Biological Identity Verification</span>
</div>

```python
from biogax import translate_sequence

orig_prot = translate_sequence(seed_sequence, cds_start=config.cds_start)
best_prot = translate_sequence(results.best_sequence, cds_start=config.cds_start)

print("Original translated protein:    ", orig_prot)
print("Best evolved sequence protein:  ", best_prot)
print("Protein sequences 100% identical:", orig_prot == best_prot)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [7]:</span>
<span>Translation Verification Result</span>
</div>
<pre class="nb-output-log compact">Original translated protein:     MHQKIYQ
Best evolved sequence protein:   MHQKIYQ
Protein sequences 100% identical: True</pre>

> **Biological Check Passed**: Even after optimizing both the 5' UTR and the CDS, the translated peptide is **100% identical** (`MHQKIYQ`). For wet-lab prioritization, you can also apply simple post-processing filters on `results.final_population`—such as removing candidates with extra upstream `AUG` codons or checking for strong Kozak bases (`A/G` at `-3` or `G/C` at `+4/+5`).

---

### Step 5: Post-Evolution Analysis & Visualization

Use BioGA-X's plotting functions to inspect where mutations occurred, how fitness converged, and how the final population balances translation efficiency against sequence similarity.

#### 5.1 Sequence Logo with Reference Alignment

Compare the Top-20 evolved mRNAs against the starting wild-type sequence. Notice how the **5' UTR** undergoes targeted edits to improve the Kozak context (and disrupt competing upstream `AUG` sites), while the **CDS** keeps the start codon intact and only adjusts silent third-codon wobble positions:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [8]:</span>
<span>Sequence Logo Plotting</span>
</div>

```python
# 5-1. Sequence Logo with Reference Alignment
fig, ax = plot_sequence_logo(
    target=results,
    ref_seq=seed_sequence,
    config=config,
    top_k=20,
    show=True
)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [8]:</span>
<span>Sequence Logo Output</span>
</div>
<div class="nb-output-image-box">
<img src="_static/tutorials/rna_sequence_logo.png" alt="RNA Sequence Logo with Reference Alignment">
<div class="nb-caption">Figure 1: Sequence logo of the Top-20 evolved mRNA candidates aligned against the wild-type reference, showing preserved reference bases alongside engineered substitutions in the 5' UTR and synonymous wobble sites in the CDS.</div>
</div>

---

#### 5.2 GA Convergence Trajectory

Track how the TISE-Net translation score and sequence similarity evolve across generations until early stopping triggers:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [9]:</span>
<span>Convergence History Plotting</span>
</div>

```python
# 5-2. GA Convergence Trajectory (Top-K)
fig_hist, ax_hist = plot_evolution_history(
    history=results,
    config=config,
    top_k=20,
    show=True
)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [9]:</span>
<span>Convergence Trajectory Output</span>
</div>
<div class="nb-output-image-box">
<img src="_static/tutorials/rna_evolution_history.png" alt="BioGA-X Evolution History Trajectory">
<div class="nb-caption">Figure 2: Dual-axis convergence curve tracking mean and Top-20 translation initiation scores alongside sequence similarity across generations.</div>
</div>

---

#### 5.3 Pareto Front Scatter Plot

View the trade-off between predicted translation initiation efficiency and sequence conservation across the final generation:

<div class="nb-cell-header">
<span class="nb-prompt-in">In [10]:</span>
<span>Pareto Scatter Plotting</span>
</div>

```python
# 5-3. Pareto Front Scatter Plot
fig_pareto, ax_pareto = plot_pareto_scatter(
    target=results,
    config=config,
    top_k=20,
    show=True
)
```

<div class="nb-output-header">
<span class="nb-prompt-out">Out [10]:</span>
<span>Pareto Front Scatter Output</span>
</div>
<div class="nb-output-image-box">
<img src="_static/tutorials/rna_pareto_scatter.png" alt="BioGA-X Pareto Front Scatter Plot">
<div class="nb-caption">Figure 3: Pareto front showing the trade-off between TISE-Net predicted translation efficiency and global sequence similarity, highlighting Top-20 balanced candidates.</div>
</div>

---

## Conclusion & Next Steps

You have successfully optimized an mRNA construct using a multi-input deep learning predictor—boosting predicted translation initiation efficiency while preserving 100% of the encoded protein sequence.

- Explore the **[API Reference](api_reference.md)** to learn more about `SynonymousMutator`, `InFrameCrossover`, and `TorchModelWrapper`.
- Try the **[Protein Sequence Optimization](protein_optimization.md)** tutorial for plastid transit peptide (pTP) engineering.
- Try the **[DNA Sequence Optimization](dna_optimization.md)** tutorial for plant promoter engineering and motif protection.
- Return to **[Tutorials Overview](tutorials.md)** to browse all guides.
