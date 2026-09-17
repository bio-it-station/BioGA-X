---
orphan: true
---

# biogax.BackgroundMutations

Static helper class providing background genetic operators for population seeding, exploratory noise, and RNA synonymous variants.

```python
from biogax import BackgroundMutations
```

---

## Standard Methods

- **`mutate_substitutions_masked(seq, mask, alphabet, min_k=1, max_k=3)`**: Random single-nucleotide substitutions at unmasked positions.
- **`insertion_masked(seq, mask, alphabet, max_seq_len, min_k=1, max_k=3)`**: Inserts nucleotides while respecting `max_seq_len`.
- **`deletion_masked(seq, mask, alphabet, min_k=1, max_k=3)`**: Deletes unmasked nucleotides.
- **`shuffle_segment_masked(seq, mask, min_len=3, max_len=8)`**: Shuffles an unmasked segment.
- **`reverse_segment_masked(seq, mask, min_len=3, max_len=8)`**: Inverts an unmasked segment.

---

## RNA-Specific Methods

- **`mutate_synonymous_codons_masked(seq, mask, cds_start, cds_end=None, has_stop_codon=False, min_k=1, max_k=5)`**:
  Mutates 1 to $k$ unmasked codons in the CDS to synonymous alternatives, strictly preserving translated amino acids.
- **`mutate_utr_substitutions_masked(seq, mask, cds_start, cds_end=None, has_stop_codon=False, alphabet=None, min_k=1, max_k=5)`**:
  Mutates 1 to $k$ unmasked nucleotides in 5' or 3' UTRs without modifying the CDS.
- **`shuffle_utr_segment_masked(seq, mask, cds_start, cds_end=None, has_stop_codon=False, min_len=3, max_len=8)`**:
  Shuffles a segment strictly confined within 5' UTR or 3' UTR.
- **`reverse_utr_segment_masked(seq, mask, cds_start, cds_end=None, has_stop_codon=False, min_len=3, max_len=8)`**:
  Reverses a segment strictly confined within 5' UTR or 3' UTR.
- **`mutate_rna_synonymous_population_seed(seq, mask, alphabet, cds_start, cds_end=None, has_stop_codon=False)`**:
  Generates diverse starting individuals for population initialization: applies synonymous CDS substitutions and optional UTR operations with 100% amino acid conservation.
