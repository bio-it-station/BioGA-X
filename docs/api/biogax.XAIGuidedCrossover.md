---
orphan: true
---

# biogax.XAIGuidedCrossover

Default crossover operator for standard DNA, RNA, and Protein sequences. Employs Integrated Gradients attribution peaks to protect key functional motifs while recombining non-critical sequence regions.

```python
from biogax import XAIGuidedCrossover
```

---

## Parameters (`__init__`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `min_k` | `int` | `3` | Minimum length of exchanged segment. |
| `max_k` | `int` | `9` | Maximum length of exchanged segment. |
| `align_mode` | `str` | `"left"` | Alignment padding direction (`"left"` or `"right"`). |

---

## How It Works
1. Smoothes parental attribution scores using a moving average window.
2. Identifies high-importance peaks (functional motifs) and inverted valley regions.
3. Biases crossover breakpoints toward valleys (low attribution), recombining parental alleles while preserving critical functional regions.
