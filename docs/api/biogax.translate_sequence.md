# biogax.translate_sequence

<div class="signature-box">
<b>biogax.translate_sequence</b>(<i>seq: str</i>, <i>cds_start: int = 0</i>, <i>cds_end: Optional[int] = None</i>) &rarr; str
</div>

Translates a nucleotide sequence (DNA or RNA) from `cds_start` to `cds_end` into an amino acid sequence using the standard genetic code.

---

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
