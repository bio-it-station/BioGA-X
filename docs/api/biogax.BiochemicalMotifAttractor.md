# biogax.BiochemicalMotifAttractor

<div class="signature-box">
<b>biogax.BiochemicalMotifAttractor</b>(<i>target_motif</i>, <i>seq_type='DNA'</i>, <i>threshold=0.8</i>, <i>protect_motif=True</i>)
</div>

Biochemical substitution matrix-guided motif attractor and protection operator.

The attractor dynamically identifies candidate sequence regions exhibiting high biochemical similarity to a target functional motif. When similarity reaches or exceeds a predefined threshold, it triggers an **instant motif formation (snap)** and optionally locks the motif in place using a boolean protection mask (`ind.mask`), shielding it from deleterious crossover and mutation events.

---

## Parameters (`__init__`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `target_motif` | `str` | *Required* | Target motif sequence to attract and protect (e.g. `'GAATATTC'`, `'CANNTG'` for DNA/RNA, or `'RGD'` for Protein). Supports standard IUPAC nucleotide ambiguity codes (`R, Y, S, W, K, M, B, D, H, V, N`) for DNA/RNA. Automatically capitalized and normalized for sequence type. |
| `seq_type` | `str` | `"DNA"` | Biological sequence modality (`"DNA"`, `"RNA"`, or `"PROTEIN"`). Determines substitution matrix and alphabet. |
| `threshold` | `float` | `0.8` | Normalized biochemical similarity threshold ($0.0 \sim 1.0$) required to trigger instant motif formation. |
| `protect_motif` | `bool` | `True` | Whether to automatically mask and lock formed motif positions in `ind.mask` so crossover and mutators will not disrupt them. |

---

## Mathematical & Biochemical Mechanism

### 1. Substitution Matrix Weighting
- **DNA / RNA**: Uses the transition/transversion substitution matrix (`TRANS` from `Bio.Align.substitution_matrices`). Transition mutations (purine $\leftrightarrow$ purine $A \leftrightarrow G$, or pyrimidine $\leftrightarrow$ pyrimidine $C \leftrightarrow T/U$) are penalized significantly less than transversions ($A/G \leftrightarrow C/T$), reflecting natural evolutionary thermodynamics. For **IUPAC degenerate positions** (e.g., `R = {A, G}`, `W = {A, T}`, `N = {A, C, G, T}`), the position score is taken as the maximum `TRANS` score across all nucleotides allowed by that IUPAC symbol:
  $$\text{Score}(a, b_{\text{IUPAC}}) = \max_{c \in S(b)} M_{\text{TRANS}}(a, c)$$
- **PROTEIN**: Evaluates physicochemical properties using `BLOSUM62`. Conservative substitutions (e.g. Lysine $\leftrightarrow$ Arginine, Aspartate $\leftrightarrow$ Glutamate) retain high similarity scores, while radical substitutions (e.g. polar $\leftrightarrow$ bulky hydrophobic) incur heavy penalties.

### 2. Candidate Window Scoring
For a sliding window $W$ of length $k = \text{len}(\text{target\_motif})$:
$$\text{Sim}(W, M) = \frac{1}{k} \sum_{i=0}^{k-1} \text{NormalizedScore}(W_i, M_i)$$
Windows overlapping with already protected mask positions (`ind.mask[i] == True`) are skipped.

### 3. Instant Attraction Snap & Locking
If $\max_W \text{Sim}(W, M) \ge \text{threshold}$, the best candidate window is instantly converted to a concrete sequence satisfying `target_motif`:
- For DNA/RNA positions with IUPAC ambiguity codes, bases that **already satisfy** the IUPAC code are preserved unchanged; mismatched bases are replaced by the **biochemically closest** valid concrete base according to `TRANS` (ties broken randomly). Degenerate IUPAC symbols are never written into evolved sequences.
- When `protect_motif=True`, all residues within $[idx, idx + k)$ are flagged as `True` in `ind.mask`.

---

## Methods

### `calc_similarity`
```python
calc_similarity(window_seq: str) -> float
```
Calculates normalized biochemical similarity ($0.0 \sim 1.0$) between a $k$-mer window sequence and `target_motif` (supporting IUPAC nucleotide ambiguity codes for DNA/RNA).

### `resolve_motif_window`
```python
resolve_motif_window(window_seq: List[str], use_u: bool = False) -> List[str]
```
Resolves a candidate window into a concrete sequence matching `target_motif`. Preserves bases already satisfying IUPAC codes and substitutes mismatches with the biochemically closest valid base.

### `find_match_positions`
```python
find_match_positions(seq_str: str, overlapping: bool = False) -> List[int]
```
Returns start indices where `target_motif` matches in `seq_str` (using IUPAC pattern matching for DNA/RNA).

### `count_matches`
```python
count_matches(seq_str: str) -> int
```
Counts non-overlapping occurrences of `target_motif` in `seq_str` (supporting IUPAC codes for DNA/RNA).

### `scan_and_protect_mask`
```python
scan_and_protect_mask(seq_str: str, mask: List[bool]) -> List[bool]
```
Scans a sequence string for occurrences matching `target_motif` (including IUPAC matches for DNA/RNA) and updates the boolean mask with protected flags (`True`).

### `scan_and_protect`
```python
scan_and_protect(individual: deap.creator.Individual) -> deap.creator.Individual
```
Scans an existing individual for occurrences matching `target_motif` and marks corresponding positions in `individual.mask`.

### `__call__`
```python
__call__(individual: deap.creator.Individual) -> deap.creator.Individual
```
Applies the full motif attractor pipeline: protects existing motif instances, computes candidate sliding window similarities, triggers instant formation if threshold is satisfied, and returns the modified individual.

---

## Examples

### Standalone Motif Attraction on DNA
```python
from deap import creator, base
from biogax.operators import BiochemicalMotifAttractor

attractor = BiochemicalMotifAttractor(
    target_motif="GAATATTC",
    seq_type="DNA",
    threshold=0.8,
    protect_motif=True
)

# Candidate sequence has 1 transition mutation (A -> G)
candidate_seq = list("CCCC" + "GGATATTC" + "AAAA")
ind = creator.Individual(candidate_seq)
ind.mask = [False] * len(candidate_seq)

# Similarity is 0.975 >= 0.8, triggering instant snap to GAATATTC
evolved_ind = attractor(ind)
print("".join(evolved_ind))  # "CCCCGAATATTCAAAA"
print(evolved_ind.mask[4:12])  # [True, True, True, True, True, True, True, True]
```

### IUPAC Degenerate Motif Attraction on DNA (e.g. E-box `CANNTG`)
```python
from deap import creator
from biogax.operators import BiochemicalMotifAttractor

attractor = BiochemicalMotifAttractor(
    target_motif="CANNTG",
    seq_type="DNA",
    threshold=0.9,
    protect_motif=True
)

# Window "CGTGTG" has 1 transition (G -> A) at position 1; N positions ("TG") are preserved
candidate_seq = list("TTTT" + "CGTGTG" + "CCCC")
ind = creator.Individual(candidate_seq)
ind.mask = [False] * len(candidate_seq)

evolved_ind = attractor(ind)
print("".join(evolved_ind))    # "TTTTCATGTGCCCC" (concrete DNA bases only)
print(evolved_ind.mask[4:10])  # [True, True, True, True, True, True]
```

### Protein BLOSUM62 Motif Guidance
```python
from biogax.operators import BiochemicalMotifAttractor

attractor = BiochemicalMotifAttractor(
    target_motif="RGD",
    seq_type="PROTEIN",
    threshold=0.75
)

# Test conservative vs radical substitutions
sim_conservative = attractor.calc_similarity("KGE")  # Lys/Glu conservative substitutions
sim_radical = attractor.calc_similarity("WGW")       # Trp radical substitutions
print(f"Conservative: {sim_conservative:.3f}, Radical: {sim_radical:.3f}")
# Conservative: > 0.75, Radical: < 0.35
```
