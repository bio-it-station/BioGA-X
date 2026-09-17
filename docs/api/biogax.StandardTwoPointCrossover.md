---
orphan: true
---

# biogax.StandardTwoPointCrossover

Classical uniform two-point genetic crossover operator without XAI attribution weighting.

```python
from biogax import StandardTwoPointCrossover
```

---

## Parameters (`__init__`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `align_mode` | `str` | `"left"` | Alignment padding direction (`"left"` or `"right"`). |

---

## How It Works
Selects two uniform random crossover points across the sequence length and swaps the enclosed subsequence and masks between the two parent individuals.
