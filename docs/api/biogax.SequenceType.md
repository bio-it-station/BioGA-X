---
orphan: true
---

# biogax.SequenceType

Enum defining supported biological sequence categories.

```python
from biogax import SequenceType
```

---

## Enum Values

| Value | String | Alphabet | Description |
| :--- | :--- | :--- | :--- |
| `SequenceType.DNA` | `"DNA"` | `['A', 'C', 'G', 'T']` | Deoxyribonucleic acid sequences. |
| `SequenceType.RNA` | `"RNA"` | `['A', 'C', 'G', 'U']` | Ribonucleic acid sequences (also compatible with T notation). |
| `SequenceType.PROTEIN` | `"PROTEIN"` | 20 standard amino acids | Amino acid polypeptide sequences. |
