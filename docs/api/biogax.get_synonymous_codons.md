---
orphan: true
---

# biogax.get_synonymous_codons

Returns a list of synonymous alternative codons for a given triplet codon (excluding the input codon itself).

```python
from biogax import get_synonymous_codons
```

---

## Signature

```python
get_synonymous_codons(codon: str) -> List[str]
```

## Details
- Automatically handles and preserves RNA (`U`) or DNA (`T`) representation.
- Returns empty list `[]` for codons with no synonymous alternatives (e.g. `ATG`/`AUG` for Met, `TGG`/`UGG` for Trp).

---

## Examples

```python
from biogax import get_synonymous_codons

print(get_synonymous_codons("GAA"))  # ['GAG'] (Glu)
print(get_synonymous_codons("AUG"))  # [] (Met)
print(get_synonymous_codons("UUU"))  # ['UUC'] (Phe)
```
