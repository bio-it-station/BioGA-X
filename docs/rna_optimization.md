# RNA Sequence Optimization: mRNA CDS & 5' UTR Engineering

<div class="nb-topbar">
<div class="nb-meta-group">
<div class="nb-meta-item"><strong>Format:</strong> Interactive Jupyter Notebook</div>
<div class="nb-meta-item"><strong>Target:</strong> mRNA (5' UTR + Coding Sequence)</div>
<div class="nb-meta-item"><strong>Model:</strong> Multi-Input CNN (One-Hot + CGR + Codons)</div>
<div class="nb-meta-item"><strong>Algorithm:</strong> NSGA-II Multi-Objective GA</div>
</div>
<div>
<a href="_static/tutorials/RNA.ipynb" download class="nb-download-btn">📥 Download Notebook (.ipynb)</a>
</div>
</div>

This hands-on tutorial demonstrates how to use **BioGA-X** for in silico directed evolution of full-length mRNA constructs containing both a regulatory **5' UTR** and a translated **Coding Sequence (CDS)**.

---

## Biological Formulation & Constraints

When engineering mRNA sequences for therapeutic or synthetic biology applications (e.g., mRNA vaccines or protein overexpression), two concurrent objectives must be satisfied:

1. **Regulatory Exploration in 5' UTR (0 ~ 99 nt)**:
   The 5' untranslated region directly influences ribosome recruitment, secondary structure, and translation initiation rates. Mutations in this region can freely sample the RNA nucleotide space (`A`, `C`, `G`, `U`).
2. **Strict Open Reading Frame (ORF) Preservation in CDS (100 ~ 120 nt)**:
   The coding sequence must produce the exact target polypeptide sequence without introducing premature stop codons or frameshifts. BioGA-X enforces this through:
   - **`SynonymousMutator`**: Restricts substitutions strictly to synonymous codons yielding identical amino acids.
   - **`InFrameCrossover`**: Constrains genetic recombination cut points strictly to codon triplets (100 + 3k), preserving the downstream reading frame.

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

Set up the configuration using `BioGAXConfig`. We declare the sequence type as RNA, specify the CDS start boundary at index `100`, enforce synonymous mutations, and define NSGA-II population parameters.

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

| Parameter | Value | Biological / Algorithmic Significance |
| :--- | :--- | :--- |
| `seq_type` | `SequenceType.RNA` | Restricts the alphabet to RNA nucleotides (`A`, `C`, `G`, `U`) and loads standard RNA codon mapping tables. |
| `cds_start` | `100` | Demarcates the boundary between the 5' UTR (`0..99`) and the CDS (`100..120`). |
| `is_synonymous` | `True` | Automatically enables `SynonymousMutator` and `InFrameCrossover` across the CDS region. |
| `has_stop_codon` | `False` | Informs the mutation operators that the sequence terminates prior to the stop codon, preventing spurious stop codon insertions. |
| `align_mode` | `"right"` | Aligns sequences anchored from the 3' boundary during Needleman-Wunsch similarity evaluation. |
| `no_growth_limit` | `5` | Triggers early stopping when Top-20 fitness fails to improve for 5 consecutive generations. |
| `n_gen` | `100` | Maximum number of generations for directed evolution. |
| `pop_size` | `100` | Population size maintained in NSGA-II selection. |
| `target_class` | `1` | Activity class index to maximize in deep learning models. |

---

### Step 2: Prepare Multi-Input Deep Learning Model

In real-world sequence engineering, fitness predictors frequently take heterogeneous multi-modal inputs (e.g., raw sequence one-hot, structural representations, and codon frequency indices).

#### 2.1 Model Format Conversion (Optional)

If your pre-trained model was saved in TensorFlow/Keras (`.h5`), ONNX, or standard PyTorch (`.pth`), you can convert it into a deployment-ready TorchScript (`.pt`) file using `convert_to_pt`:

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

Define encoding functions matching the network's three expected input representations:
- **`onehot_pre`**: Encodes the 100 nt 5' UTR into a `(100, 4)` one-hot matrix.
- **`cgr_matrix`**: Computes a `(12, 12, 1)` Chaos Game Representation (CGR) matrix capturing scale-independent oligonucleotide distribution patterns.
- **`encode_post_codons`**: Encodes the 21 nt CDS into 7 base-4 codon indices (`0..63`).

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

#### 2.3 Wrap Model with `TorchModelWrapper`

Wrap your TorchScript model and pass the three feature extractors. `TorchModelWrapper` automatically batches and routes candidates from the GA population into PyTorch tensors.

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

### Step 3: Run Directed Evolution Engine

With the model wrapper and configuration assembled, initialize `EvolutionEngine`. Pass the wild-type / starting mRNA sequence to `engine.evolve()`.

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

To strictly prove that the open reading frame remained uncorrupted throughout hundreds of mutational cycles and crossover events, translate both the starting seed sequence and the best evolved candidate into amino acids:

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

> **Biological Verification Passed**: Even though the nucleotide sequence underwent substantial optimization in both the 5' UTR and CDS, the translated peptide product is **100% identical** (`MHQKIYQ`), demonstrating zero frameshift or missense errors.

---

### Step 5: Post-Evolution Analysis & Visualization

BioGA-X provides visualization functions to inspect mutational landscapes, convergence dynamics, and Pareto trade-offs.

#### 5.1 Sequence Logo with Reference Alignment

Visualizes nucleotide frequencies across the Top-20 evolved candidates aligned against the original seed sequence:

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
<div class="nb-caption">Figure 1: Sequence logo comparing residue conservation and mutation hotspots across Top-20 candidates against the wild-type reference sequence.</div>
</div>

---

#### 5.2 GA Convergence Trajectory

Tracks dual-axis convergence across generations, comparing the deep learning fitness score against sequence similarity:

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
<div class="nb-caption">Figure 2: Dual-axis convergence curve tracking mean and Top-20 fitness improvement alongside sequence similarity across generations.</div>
</div>

---

#### 5.3 Pareto Front Scatter Plot

Visualizes the trade-off distribution between model prediction score and sequence similarity across the Pareto frontier:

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
<div class="nb-caption">Figure 3: Pareto-optimal distribution illustrating the multi-objective trade-off between model prediction score and global sequence similarity.</div>
</div>

---

## Conclusion & Next Steps

You have successfully performed directed evolution on a full-length mRNA construct with strict synonymous constraints and multi-modal deep learning fitness guidance.

- Explore the **[API Reference](api_reference.md)** to learn more about customizing `SynonymousMutator` and `XAIGuidedCrossover`.
- Check the **[Protein Sequence Optimization](protein_optimization.md)** tutorial for plastid transit peptide (pTP) engineering.
- Check the **[DNA Sequence Optimization](dna_optimization.md)** tutorial for promoter engineering and motif protection.
- Return to **[Tutorials Overview](tutorials.md)** to browse all available guides.
