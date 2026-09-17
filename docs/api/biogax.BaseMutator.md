---
orphan: true
---

# biogax.BaseMutator

Abstract Base Class for all mutation operators in BioGA-X.

```python
from biogax.operators import BaseMutator
```

---

## Subclassing Interface

```python
class CustomMutator(BaseMutator):
    def __call__(self, ind, alphabet, saliency=None):
        # Mutate individual in-place or return modified individual
        return ind
```
