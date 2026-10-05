# biogax.BackgroundMutations

<div class="signature-box">
<b>class biogax.BackgroundMutations</b>
</div>

Static helper class providing background genetic operators for population seeding, exploratory noise, and RNA synonymous variants.

---

## Standard Methods

- **`mutate_substitutions_masked(seq, mask, alphabet, min_k=1, max_k=3)`**: Random single-nucleotide substitutions at unmasked positions.
- **`insertion_masked(seq, mask, alphabet, max_seq_len, min_k=1, max_k=3)`**: Inserts nucleotides while respecting `max_seq_len`.
- **`deletion_masked(seq, mask, alphabet, min_k=1, max_k=3)`**: Deletes unmasked nucleotides.
- **`shuffle_segment_masked(seq, mask, min_len=3, max_len=8)`**: Shuffles an unmasked segment.
- **`reverse_segment_masked(seq, mask, min_len=3, max_len=8)`**: Inverts an unmasked segment.


