# biogax.plot_evolution_history

<div class="signature-box">
<b>biogax.plot_evolution_history</b>(<i>history</i>, <i>config=None</i>, <i>top_k=None</i>, <i>title=None</i>, <i>ax=None</i>, <i>figsize=(8.0, 4.5)</i>, <i>dpi=300</i>, <i>save_path=None</i>, <i>show=False</i>) &rarr; Tuple[Figure, Axes]
</div>

Plots the generation-by-generation evolution convergence trajectory for Top-K individuals across generations on a dual-axis plot (Model Score vs. Sequence Similarity).

---

## Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `history` | `Union[EvolutionResult, pd.DataFrame]` | *Required* | `EvolutionResult` object or `history_df` DataFrame. |
| `config` | `BioGAXConfig` | `None` | Configuration object used to retrieve `top_k`. |
| `top_k` | `int` | `None` | Top-K threshold to annotate (defaults to `config.top_k` or `20`). |
| `save_path` | `str` | `None` | Filepath to save the plot figure. |
| `show` | `bool` | `False` | Whether to call `plt.show()`. |

---

## Example

```python
from biogax import plot_evolution_history

fig, ax = plot_evolution_history(
    history=result,
    config=config,
    top_k=20,
    save_path="convergence.png",
    show=True
)
```
