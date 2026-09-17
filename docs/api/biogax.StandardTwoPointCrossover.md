# biogax.StandardTwoPointCrossover

<div class="signature-box">
<b>biogax.StandardTwoPointCrossover</b>(<i>min_k=3</i>, <i>max_k=9</i>, <i>align_mode='left'</i>)
</div>

Classical uniform two-point genetic crossover operator without XAI attribution weighting.

---

## Parameters (`__init__`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `min_k` | `int` | `3` | Minimum length of exchanged segment. |
| `max_k` | `int` | `9` | Maximum length of exchanged segment. |
| `align_mode` | `str` | `"left"` | Alignment padding direction (`"left"` or `"right"`). |

---

## How It Works
Selects two uniform random crossover points across the sequence length and swaps the enclosed subsequence and masks between the two parent individuals.
