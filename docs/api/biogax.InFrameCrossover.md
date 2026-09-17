---
orphan: true
---

# biogax.InFrameCrossover

Specialized crossover operator for RNA sequences containing an open reading frame (CDS). Protects the biological reading frame and strictly avoids frameshift mutations.

```python
from biogax import InFrameCrossover
```

---

## Parameters (`__init__`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `min_k` | `int` | `3` | Minimum segment length in residue units (codons in CDS). |
| `max_k` | `int` | `9` | Maximum segment length in residue units (codons in CDS). |
| `align_mode` | `str` | `"left"` | Alignment padding direction (`"left"` or `"right"`). |
| `cds_start` | `Optional[int]` | `None` | 0-indexed start index of the coding sequence. |
| `cds_end` | `Optional[int]` | `None` | Exclusive end index of the coding sequence. |
| `has_stop_codon` | `bool` | `False` | Whether terminal 3 nucleotides represent a stop codon. |

---

## Reading Frame Protection Mechanism
- **Within the CDS Region (`[cds_start, cds_end)`)**:
  - Both crossover cut points and exchanged segment lengths are strictly aligned to codon triplet boundaries (`cds_start + 3*k`, length as a multiple of 3).
  - Guarantees that the reading frame is never shifted, preventing insertion/deletion of fractional codons.
- **In 5' UTR (`[0, cds_start)`) and 3' UTR (`[cds_end, L)`)**:
  - Standard arbitrary single-nucleotide cut sites are allowed.
- **Mask Protection**:
  - Automatically skips regions marked as protected in `ind.mask`.

---

## Example

```python
from biogax import InFrameCrossover
from deap import creator

cx = InFrameCrossover(cds_start=12, cds_end=42, has_stop_codon=True)
child1, child2 = cx(parent1, parent2)
```
