# biogax.SequenceType

<div class="signature-box">
<b>class biogax.SequenceType</b>(<i>str</i>, <i>Enum</i>)
</div>

Enum defining supported biological sequence categories.

---

## Enum Values

| Value | String | Alphabet | Description |
| :--- | :--- | :--- | :--- |
| `SequenceType.PROTEIN` | `"PROTEIN"` | 20 standard amino acids | Amino acid polypeptide sequences. |
| `SequenceType.DNA` | `"DNA"` | `['A', 'C', 'G', 'T']` | Deoxyribonucleic acid sequences. |
| `SequenceType.RNA` | `"RNA"` | `['A', 'C', 'G', 'U']` | Ribonucleic acid sequences (also compatible with T notation). |
