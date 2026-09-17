---
orphan: true
---

# biogax.resolve_cds_boundaries

Helper function to resolve and validate `(cds_start, cds_end)` index boundaries based on sequence length, user configuration, and stop codon presence.

```python
from biogax.operators import resolve_cds_boundaries
```

---

## Signature

```python
resolve_cds_boundaries(
    seq_len: int,
    cds_start: Optional[int],
    cds_end: Optional[int],
    has_stop_codon: bool
) -> Tuple[int, int]
```

## Details
- If `cds_start` is `None`, returns `(0, seq_len)`.
- If `cds_end` is `None` and `has_stop_codon` is `True`, sets `cds_end = seq_len`.
- If `cds_end` is `None` and `has_stop_codon` is `False`, sets `cds_end` to the nearest lower multiple of 3 from `cds_start`.
