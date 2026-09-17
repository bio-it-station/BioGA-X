# biogax.BaseCrossover

<div class="signature-box">
<b>class biogax.BaseCrossover</b>(<i>ABC</i>)
</div>

Abstract Base Class for all crossover operators in BioGA-X.

---

## Subclassing Interface

```python
class CustomCrossover(BaseCrossover):
    def __call__(self, ind1, ind2, saliency1=None, saliency2=None):
        # Perform crossover and return (child1, child2)
        return ind1, ind2
```
