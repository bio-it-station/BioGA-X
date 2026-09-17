---
orphan: true
---

# biogax.BaseCrossover

Abstract Base Class for all crossover operators in BioGA-X.

```python
from biogax.operators import BaseCrossover
```

---

## Subclassing Interface

```python
class CustomCrossover(BaseCrossover):
    def __call__(self, ind1, ind2, saliency1=None, saliency2=None):
        # Perform crossover and return (child1, child2)
        return ind1, ind2
```
