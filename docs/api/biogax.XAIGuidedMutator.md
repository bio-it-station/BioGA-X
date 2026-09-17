# biogax.XAIGuidedMutator

<div class="signature-box">
<b>biogax.XAIGuidedMutator</b>(<i>base_prob=0.05</i>, <i>factor=3.0</i>)
</div>

XAI-guided mutation operator. Inverts Integrated Gradients attribution scores into position-specific mutation probabilities to concentrate variation on low-importance positions while preserving functional hotspots.

---

## Parameters (`__init__`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `base_prob` | `float` | `0.05` | Baseline mutation probability. |
| `factor` | `float` | `3.0` | Maximum attribution scaling multiplier applied to low-saliency positions. |

---

## How It Works
- Positions with high feature attribution (key functional residues) have reduced mutation probabilities.
- Positions with low feature attribution receive elevated mutation probabilities up to `factor * base_prob`.
- Positions marked as `True` in `ind.mask` are completely protected from mutation.
