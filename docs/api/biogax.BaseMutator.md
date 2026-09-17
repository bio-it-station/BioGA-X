# biogax.BaseMutator

<div class="signature-box">
<b>class biogax.BaseMutator</b>(<i>ABC</i>)
</div>

Abstract Base Class for all mutation operators in BioGA-X.

---

## Subclassing Interface

```python
class CustomMutator(BaseMutator):
    def __call__(self, ind, alphabet, saliency=None):
        # Mutate individual in-place or return modified individual
        return ind
```
