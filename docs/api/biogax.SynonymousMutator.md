# biogax.SynonymousMutator

<div class="signature-box">
<b>biogax.SynonymousMutator</b>(<i>indpb=0.05</i>, <i>cds_start=None</i>, <i>cds_end=None</i>, <i>has_stop_codon=False</i>)
</div>

Specialized mutation operator tailored for RNA sequences with coding regions (CDS). Enforces strictly synonymous codon substitutions within the CDS to preserve the translated protein sequence.

---

## Parameters (`__init__`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `indpb` | `float` | `0.05` | Per-codon / per-nucleotide mutation probability. |
| `cds_start` | `Optional[int]` | `None` | 0-indexed start position of the coding sequence. |
| `cds_end` | `Optional[int]` | `None` | Exclusive end position of the coding sequence. |
| `has_stop_codon` | `bool` | `False` | Whether sequence terminates with a stop codon. |

---

## Mutation Behavior Across Regions
1. **5' UTR (`0` to `cds_start`)**: Random point substitutions for unmasked nucleotides at probability `indpb`.
2. **CDS Region (`cds_start` to `cds_end`)**:
   - Codons mutate strictly to synonymous alternatives retrieved via `get_synonymous_codons`.
   - **Protein Identity**: 100% preserved.
   - **Stop Codon Safety**: When `has_stop_codon=False`, strictly avoids generating premature stop codons (`UAA`, `UAG`, `UGA`).
3. **3' UTR (`cds_end` to end)**: Random point substitutions for unmasked nucleotides at probability `indpb`.
4. **Masking**: Any codon or nucleotide with `mask[pos] == True` is skipped.

---

## Example

```python
from biogax import SynonymousMutator

mutator = SynonymousMutator(indpb=0.1, cds_start=12, cds_end=42, has_stop_codon=True)
mutated_ind = mutator(individual, alphabet=['A', 'C', 'G', 'U'])
```
