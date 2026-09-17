# biogax.resolve_cds_boundaries

<div class="signature-box">
<b>biogax.resolve_cds_boundaries</b>(<i>seq_len: int</i>, <i>cds_start: Optional[int]</i>, <i>cds_end: Optional[int]</i>, <i>has_stop_codon: bool</i>) &rarr; Tuple[int, int]
</div>

Helper function to resolve and validate `(cds_start, cds_end)` index boundaries based on sequence length, user configuration, and stop codon presence.

---

## Details
- If `cds_start` is `None`, returns `(0, seq_len)`.
- If `cds_end` is `None` and `has_stop_codon` is `True`, sets `cds_end = seq_len`.
- If `cds_end` is `None` and `has_stop_codon` is `False`, sets `cds_end` to the nearest lower multiple of 3 from `cds_start`.
