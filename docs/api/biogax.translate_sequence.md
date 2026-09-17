---
orphan: true
---

# biogax.translate_sequence

Translates a nucleotide sequence (DNA or RNA) from `cds_start` to `cds_end` into an amino acid sequence using the standard genetic code.

```python
from biogax import translate_sequence
```

---

## Signature

```python
translate_sequence(
    seq: str,
    cds_start: int = 0,
    cds_end: Optional[int] = None
) -> str
```

## Parameters
- **`seq`**: Nucleotide sequence string.
- **`cds_start`**: 0-indexed start position (default `0`).
- **`cds_end`**: Exclusive end position (default `None`, translates to end of sequence).

## Returns
- **`str`**: Translated amino acid sequence (e.g. `'MAKDMEVGT*'`).

---

## Example

```python
from biogax import translate_sequence

rna = "CUGCACUCUGUUAUGGCAAAAGAUAUGGAGGUUGGUACUUAA"
protein = translate_sequence(rna, cds_start=12, cds_end=42)
print("Protein:", protein)  # 'MAKDMEVGT*'
```
