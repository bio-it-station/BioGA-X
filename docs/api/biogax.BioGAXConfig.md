# biogax.BioGAXConfig

<div class="signature-box">
<b>biogax.BioGAXConfig</b>(<i>seq_type=SequenceType.PROTEIN</i>, <i>max_seq_len=100</i>, <i>target_class=1</i>, <i>num_classes=2</i>, <i>pop_size=100</i>, <i>n_gen=100</i>, <i>base_mut_prob=0.05</i>, <i>align_mode='left'</i>, <i>allow_indels=False</i>, <i>top_k=20</i>, <i>growth_threshold=0.001</i>, <i>no_growth_limit=3</i>, <i>cnn_weight=0.5</i>, <i>sim_weight=0.5</i>, <i>cds_start=None</i>, <i>cds_end=None</i>, <i>has_stop_codon=False</i>, <i>is_synonymous=True</i>, <i>target_motif=None</i>, <i>motif_threshold=0.8</i>, <i>protect_motif=True</i>, <i>ig_steps=30</i>, <i>xai_guided_p=0.5</i>, <i>device='cuda'</i>)
</div>

Central configuration dataclass managing all genetic algorithm hyperparameters, sequence specifications, multi-objective weights, RNA/CDS constraints, motif attraction and protection settings, XAI guidance parameters, and hardware execution options.

---

## Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `seq_type` | `SequenceType` | `SequenceType.PROTEIN` | Type of biological sequence (`PROTEIN`, `DNA`, or `RNA`). Automatically determines the vocabulary alphabet. |
| `max_seq_len` | `int` | `100` | Maximum sequence length for input padding / one-hot matrix representation. |
| `target_class` | `int` | `1` | Target class output index in the model prediction to maximize. |
| `num_classes` | `int` | `2` | Total number of classes predicted by the model. |
| `pop_size` | `int` | `100` | Genetic algorithm population size per generation. |
| `n_gen` | `int` | `100` | Maximum number of evolution generations. |
| `base_mut_prob` | `float` | `0.05` | Base mutation probability for unmasked residue positions. |
| `align_mode` | `str` | `"left"` | Sequence alignment anchor mode (`"left"` or `"right"`). |
| `allow_indels` | `bool` | `False` | Whether to permit insertions and deletions in background mutations. |
| `top_k` | `int` | `20` | Number of elite individuals tracked for calculating population convergence and early stopping. |
| `growth_threshold` | `float` | `0.001` | Minimum fitness improvement required across generations to reset stagnation counter. |
| `no_growth_limit` | `int` | `3` | Maximum consecutive stagnant generations allowed before early stopping triggers. |
| `cnn_weight` | `float` | `0.5` | Weight for deep learning model score in multi-objective Pareto evaluation and best individual selection. |
| `sim_weight` | `float` | `0.5` | Weight for sequence similarity (Needleman–Wunsch) in multi-objective Pareto evaluation and selection. |
| `cds_start` | `Optional[int]` | `None` | 0-indexed start position of the coding sequence (CDS) within the sequence (e.g. index of AUG/ATG). |
| `cds_end` | `Optional[int]` | `None` | Exclusive end position of the CDS. If `None`, dynamically calculated based on sequence length and `has_stop_codon`. |
| `has_stop_codon` | `bool` | `False` | Whether the sequence/CDS terminates with a stop codon. If `True`, the terminal 3 nucleotides are automatically protected. |
| `is_synonymous` | `bool` | `True` | Whether to strictly enforce synonymous codon mutations in the CDS when `seq_type == SequenceType.RNA` and `cds_start` is specified. |
| `target_motif` | `Optional[str]` | `None` | Target motif sequence to attract and protect (e.g. `'GAATATTC'`, `'CANNTG'`, or `'RGD'`). Supports standard IUPAC nucleotide ambiguity codes (`A, C, G, T/U, R, Y, S, W, K, M, B, D, H, V, N`) for DNA/RNA. Validated and normalized in `__post_init__`. |
| `motif_threshold` | `float` | `0.8` | Biochemical similarity threshold ($0.0 \sim 1.0$) to trigger instant motif formation during evolution. |
| `protect_motif` | `bool` | `True` | Whether to lock and shield formed motif instances from crossover and mutation via boolean masking. |
| `ig_steps` | `int` | `30` | Number of Riemann integral approximation steps for Captum Integrated Gradients (IG). |
| `xai_guided_p` | `float` | `0.5` | Probability of applying XAI-guided operators vs. standard genetic operators. |
| `device` | `str` | `"cuda"` | Hardware compute device (`"cuda"` or `"cpu"`). |

---

## Validation & Normalization (`__post_init__`)

When `target_motif` is defined:
1. Strips leading/trailing whitespace and converts to uppercase.
2. Automatically converts `'T'` to `'U'` for RNA sequences, or `'U'` to `'T'` for DNA sequences.
3. Validates motif characters against the modality alphabet — including all 15 standard **IUPAC nucleotide ambiguity codes** (`A, C, G, T/U, R, Y, S, W, K, M, B, D, H, V, N`) for DNA/RNA, or the 20 canonical amino acids for Protein; raises `ValueError` if invalid residues are present.

> **IUPAC Nucleotide Codes Supported (DNA / RNA):**
> `R` (A/G), `Y` (C/T or C/U), `S` (G/C), `W` (A/T or A/U), `K` (G/T or G/U), `M` (A/C), `B` (C/G/T or C/G/U), `D` (A/G/T or A/G/U), `H` (A/C/T or A/C/U), `V` (A/C/G), and `N` (any base). Evolved sequences always remain concrete (`A, C, G, T/U`).

---

## Properties

| Property | Type | Description |
| :--- | :--- | :--- |
| `alphabet` | `List[str]` | Token vocabulary list corresponding to `seq_type`. |
| `normalized_weights` | `Tuple[float, float]` | Returns `(w_cnn, w_sim)` normalized so that $w_{\text{cnn}} + w_{\text{sim}} = 1.0$. If $cnn\_weight + sim\_weight \le 0$, defaults to `(0.5, 0.5)`. |

---

## Examples

### 1. Protein Optimization
```python
from biogax import BioGAXConfig, SequenceType

config = BioGAXConfig(
    seq_type=SequenceType.PROTEIN,
    max_seq_len=70,
    pop_size=100,
    n_gen=100,
    target_class=1,
    cnn_weight=0.5,
    sim_weight=0.5,
    device="cuda"
)
print("Normalized weights:", config.normalized_weights)  # (0.5, 0.5)
```

### 2. DNA Promoter Optimization with Motif Attraction & Protection
```python
from biogax import BioGAXConfig, SequenceType

config = BioGAXConfig(
    seq_type=SequenceType.DNA,
    max_seq_len=1500,
    pop_size=100,
    n_gen=30,
    base_mut_prob=0.01,
    target_motif="GAATATTC",  # Transcription factor binding motif
    motif_threshold=0.8,      # Biochemical similarity trigger threshold
    protect_motif=True,       # Shield motif from mutation once formed
    device="cuda"
)
```

### 3. RNA Synonymous Evolution Configuration
```python
from biogax import BioGAXConfig, SequenceType

config = BioGAXConfig(
    seq_type=SequenceType.RNA,
    max_seq_len=42,
    cds_start=12,
    cds_end=42,
    has_stop_codon=True,
    is_synonymous=True,
    cnn_weight=0.6,
    sim_weight=0.4,
    device="cuda"
)
```
