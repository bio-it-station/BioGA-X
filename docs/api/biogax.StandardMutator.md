---
orphan: true
---

# biogax.StandardMutator

Standard uniform point mutation operator. Applies random substitutions to unmasked positions at a uniform mutation probability `indpb`.

```python
from biogax import StandardMutator
```

---

## Parameters (`__init__`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `indpb` | `float` | `0.05` | Per-position independent mutation probability. |
